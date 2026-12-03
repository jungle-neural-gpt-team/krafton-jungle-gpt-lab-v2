# -*- coding: utf-8 -*-
"""
E3 사전 실험 — stride가 입력 시퀀스 수·데이터 중복·epoch 비용에 미치는 영향.

핵심 질문
---------
E2에서 고른 max_length를 고정했을 때, 슬라이딩 윈도를 얼마씩 옮길 것인가?
stride를 줄이면 입력 시퀀스가 늘어나지만, 그것이 "새 데이터"인지 "같은 토큰의 반복"인지 측정한다.

고정 조건
---------
- 토크나이저: experiments/e1_report/tokenizer.json (vocab 1,000, E1)
- max_length: experiments/e2_report/e2_results.json의 chosen_max_length (없으면 128)
- batch_size = 8 (LIGHT_TRAIN), drop_last=True 기준 step 수
- 검증 데이터는 stride와 무관하게 stride = max_length로 고정해야 공정하다. (후속 학습 실험 규칙)

변경 변수
---------
stride: max_length × 0.25 / 0.50 / 0.75 / 1.00

지금 측정하는 것 (✅) — 실제 GPTDatasetV1로 생성한 결과
-----------------------------------------------------
- 입력 시퀀스 수, epoch당 학습 횟수, epoch당 처리 토큰 수 (stride = max_length 대비 배수)
- 인접 입력 시퀀스 간 실제 중복 토큰 수 (생성된 텐서에서 직접 확인)
- 중복 토큰 비율, 토큰당 평균 등장 횟수, 한 번도 안 쓰이는 꼬리 토큰
- Dataset 생성 시간, Dataset 텐서 메모리
- 교차: max_length 32/64/128/256 × stride 비율 1/4/1/2/3/4/1 (16개 조합)의 입력 시퀀스 수·학습 횟수

아직 측정할 수 없는 것 (⏸ 모델/학습 구현 후)
------------------------------------------
- Training / Validation Loss, train-val 격차(과적합 여부), 실제 학습 시간

실행 (프로젝트 루트, E2 다음에)
-----------------------------
    python -m experiments.e3_stride

결과 파일 (experiments/e3_report/)
---------------------------------
e3_results.json, e3_stride_results.csv, e3_stride.png, e3_repeat.png, e3_ngram_baseline.csv,
e3_cross_results.csv, e3_cross.png
"""

import json
import math
import time
from collections import Counter

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

from experiments._common import (
    BLUE, GRAY, HERE, LIGHT_CHARS, LM_TRAIN_PATH, LM_VAL_PATH, TEXT, CachedTokenizer,
    environment_info, finish_figure, hbars, load_tokenizer, question_figure,
    save_csv, save_figure, save_json, set_korean_font, style_axis,
)
from src.dataset import GPTDatasetV1

REPORT_DIR = HERE / "e3_report"
E2_RESULTS = HERE / "e2_report" / "e2_results.json"

STRIDE_RATIOS = [0.25, 0.50, 0.75, 1.00]
CROSS_MAX_LENGTHS = [32, 64, 128, 256]
# 2단계 2×2 학습 조합 (설계 문서 4.2절): (max_length, stride 비율) → 번호
TRAIN_CELLS = {(64, 1.00): "①", (64, 0.50): "②", (128, 1.00): "③", (128, 0.50): "④"}
RATIO_LABELS = {0.25: "1/4", 0.50: "1/2", 0.75: "3/4", 1.00: "1"}
BATCH_SIZE = 8
DEFAULT_MAX_LENGTH = 128


def chosen_max_length() -> tuple[int, str]:
    if E2_RESULTS.exists():
        data = json.loads(E2_RESULTS.read_text(encoding="utf-8"))
        return int(data["chosen_max_length"]), "e2_results.json"
    print(f"[알림] {E2_RESULTS.name}가 없어 max_length={DEFAULT_MAX_LENGTH}을 사용합니다.")
    return DEFAULT_MAX_LENGTH, "default"


def measure(text: str, tokenizer: CachedTokenizer, L: int, stride: int) -> dict:
    n_tokens = len(tokenizer.encode(text))

    t0 = time.perf_counter()
    ds = GPTDatasetV1(text, tokenizer, max_length=L, stride=stride)
    build = time.perf_counter() - t0

    samples = len(ds)

    # 인접 입력 시퀀스 실제 중복: 다음 윈도의 앞부분 == 이전 윈도의 뒷부분인 길이
    overlap_measured = 0
    if samples >= 2:
        a, b = ds.input_ids[0], ds.input_ids[1]
        overlap_measured = L - stride if bool((a[stride:] == b[: L - stride]).all()) else -1

    # 원본 토큰 위치마다 몇 개의 input 윈도에 등장하는지 (차분 배열)
    diff = np.zeros(n_tokens + 1, dtype=np.int64)
    starts = np.arange(samples) * stride
    np.add.at(diff, starts, 1)
    np.add.at(diff, starts + L, -1)
    uses = np.cumsum(diff)[:n_tokens]
    covered = uses > 0

    tokens_processed = samples * L
    tensor_bytes = sum(t.numel() * t.element_size() for t in ds.input_ids + ds.target_ids)
    return {
        "total_tokens": n_tokens,
        "samples": samples,
        "steps_per_epoch": samples // BATCH_SIZE,
        "overlap_tokens": L - stride,
        "overlap_tokens_measured": overlap_measured,
        "duplicate_token_ratio": round(1 - covered.sum() / tokens_processed, 5) if tokens_processed else 0.0,
        "avg_uses_per_token": round(float(uses[covered].mean()), 4) if covered.any() else 0.0,
        "max_uses_per_token": int(uses.max()) if n_tokens else 0,
        "unused_tail_tokens": int((~covered).sum()),
        "tokens_processed_per_epoch": tokens_processed,
        "dataset_build_seconds": round(build, 4),
        "dataset_tensor_MB": round(tensor_bytes / 2**20, 3),
    }


def plot(rows_full, rows_light, L, path):
    """질문: stride를 줄이면 데이터가 늘어날까?"""
    labels = [f"stride {r['stride']}" for r in rows_full]
    total = rows_full[0]["total_tokens"]
    fig, axes = question_figure(
        ncols=2, figsize=(13, 4.4), sharey=True,
        title="stride를 줄이면 데이터가 늘어날까?",
        subtitle=f"조건: max_length {L} 고정   |   데이터: 학습 텍스트 {total:,}토큰   |   생성: GPTDatasetV1",
    )
    samples = [r["samples"] for r in rows_full]
    hbars(axes[0], labels, samples, [f"{v:,}개" for v in samples],
          xlabel="입력 시퀀스 수 (개)", panel_title="만들어지는 입력 시퀀스 수")
    uses = [r["avg_uses_per_token"] for r in rows_full]
    hbars(axes[1], labels, uses, [f"{v:.2f}회" for v in uses], color=GRAY,
          xlabel="원본 토큰 하나가 들어가는 입력 시퀀스 수 (회, 평균)",
          panel_title="같은 토큰이 반복되는 횟수")
    finish_figure(fig)
    save_figure(fig, path)


def measure_cross(full_text, light_text, tok) -> list[dict]:
    """max_length × stride 비율 16개 조합을 실제 GPTDatasetV1로 생성해 입력 시퀀스 수·학습 횟수 측정."""
    rows = []
    for L in CROSS_MAX_LENGTHS:
        for ratio in STRIDE_RATIOS:
            stride = max(1, int(L * ratio))
            full = GPTDatasetV1(full_text, tok, max_length=L, stride=stride)
            light = GPTDatasetV1(light_text, tok, max_length=L, stride=stride)
            rows.append({
                "max_length": L,
                "stride": stride,
                "stride_ratio": ratio,
                "overlap_ratio": round(1 - stride / L, 4),
                "repeat_per_token": round(L / stride, 2),
                "full_samples": len(full),
                "light_samples": len(light),
                "light_steps_per_epoch": len(light) // BATCH_SIZE,
                "train_cell": TRAIN_CELLS.get((L, ratio), ""),
            })
    return rows


def plot_cross(rows, path):
    """질문: max_length를 바꾸면 배치 개수(= 가중치를 고치는 횟수)도 달라질까?

    열을 stride 비율이 아니라 stride 값 그대로 두어, 같은 열(같은 stride)이면
    max_length가 달라도 배치 개수가 같다는 것이 세로로 바로 보이게 한다.
    """
    strides = sorted({r["stride"] for r in rows})
    nrow, ncol = len(CROSS_MAX_LENGTHS), len(strides)
    grid = np.full((nrow, ncol), np.nan)
    overlap = {}
    for r in rows:
        i, j = CROSS_MAX_LENGTHS.index(r["max_length"]), strides.index(r["stride"])
        grid[i, j] = r["light_steps_per_epoch"]
        overlap[(i, j)] = 1 - r["stride"] / r["max_length"]

    fig, ax = question_figure(
        figsize=(14, 5.8),
        title="max_length를 바꾸면 배치 개수도 달라질까?",
        subtitle=(f"데이터: Light 텍스트 {LIGHT_CHARS:,}자   |   칸: 배치 개수 (batch_size {BATCH_SIZE}), 아래는 겹침 비율   |   주황 ①~④: 학습할 조합"),
    )
    vals = grid[~np.isnan(grid)]
    norm = LogNorm(vmin=vals.min() * 0.6, vmax=vals.max() * 1.6)
    ax.imshow(np.ma.masked_invalid(grid), cmap="Blues", norm=norm, aspect="auto")
    threshold = np.sqrt(vals.min() * vals.max()) * 1.6
    for i in range(nrow):
        for j in range(ncol):
            if np.isnan(grid[i, j]):
                continue
            color = "white" if grid[i, j] > threshold else TEXT
            ax.text(j, i - 0.1, f"{int(grid[i, j]):,}개", ha="center", va="center",
                    fontsize=12.5, fontweight="bold", color=color)
            ax.text(j, i + 0.24, f"겹침 {overlap[(i, j)] * 100:.0f}%", ha="center", va="center",
                    fontsize=9.5, color=color)
    for (L, ratio), mark in TRAIN_CELLS.items():
        i, j = CROSS_MAX_LENGTHS.index(L), strides.index(int(L * ratio))
        ax.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False,
                               edgecolor="#f47230", linewidth=2.5))
        ax.text(j - 0.42, i - 0.40, mark, ha="left", va="top", fontsize=12,
                fontweight="bold", color="#f47230")

    ax.set_xticks(range(ncol))
    ax.set_xticklabels([f"{s}" for s in strides], fontweight="bold", color=TEXT, fontsize=11)
    ax.set_yticks(range(nrow))
    ax.set_yticklabels([f"max_length {L}" for L in CROSS_MAX_LENGTHS],
                       fontweight="bold", color=TEXT, fontsize=11)
    ax.set_xlabel("stride (다음 입력 시퀀스를 몇 토큰 옮겨서 자르는지)", fontweight="bold")
    ax.set_xticks(np.arange(-0.5, ncol, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrow, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    finish_figure(fig)
    save_figure(fig, path)


def ngram_baselines(train_ids: list[int], val_ids: list[int], vocab_size: int, k: float = 0.1) -> list[dict]:
    """개수만 세는 단순한 모델의 loss(교차 엔트로피, 자연로그).

    학습 데이터에서 "앞 토큰 n−1개 다음에 이 토큰이 나온 횟수"를 세어 확률로 쓴다(add-k 스무딩).
    GPT 학습 전후의 loss를 비교할 기준선이고, 더 세밀하게 외울수록 학습·검증 loss 차이가
    벌어지는 과대적합의 모습도 보여 준다.
    """
    uni = Counter(train_ids)
    bi = Counter(zip(train_ids, train_ids[1:]))
    tri = Counter(zip(train_ids, train_ids[1:], train_ids[2:]))
    n = len(train_ids)

    def ce_uniform(seq):
        return math.log(vocab_size)

    def ce_unigram(seq):
        return -sum(math.log((uni[x] + 1) / (n + vocab_size)) for x in seq) / len(seq)

    def ce_bigram(seq):
        pairs = list(zip(seq, seq[1:]))
        return -sum(math.log((bi[(a, b)] + k) / (uni[a] + k * vocab_size)) for a, b in pairs) / len(pairs)

    def ce_trigram(seq):
        triples = list(zip(seq, seq[1:], seq[2:]))
        return -sum(math.log((tri[(a, b, c)] + k) / (bi[(a, b)] + k * vocab_size))
                    for a, b, c in triples) / len(triples)

    rows = []
    for name, how, fn in (
        ("무작위 추측", "모든 토큰을 같은 확률로", ce_uniform),
        ("빈도만 앎", "자주 나온 토큰일수록 높은 확률", ce_unigram),
        ("앞 토큰 1개를 봄", "A 다음에 B가 나온 횟수", ce_bigram),
        ("앞 토큰 2개를 봄", "A B 다음에 C가 나온 횟수", ce_trigram),
    ):
        tr, va = fn(train_ids), fn(val_ids)
        rows.append({"model": name, "how": how, "train_loss": round(tr, 3),
                     "val_loss": round(va, 3), "gap": round(va - tr, 3)})
    return rows


def plot_repeat(rows_full, L, path):
    """질문: stride를 줄이면 새 데이터가 늘어날까? 막대 = 새 토큰(원본) + 반복된 토큰."""
    order = sorted(rows_full, key=lambda r: -r["stride_ratio"])     # 비율 1 → 1/4
    labels = [f"stride {r['stride']}\n입력 시퀀스 {r['samples']:,}개\n배치 {r['steps_per_epoch']:,}개"
              for r in order]
    new_tok = [r["total_tokens"] / 1e6 for r in order]
    processed = [r["tokens_processed_per_epoch"] / 1e6 for r in order]
    repeat = [p - n for p, n in zip(processed, new_tok)]
    xs = list(range(len(order)))

    fig, ax = question_figure(
        figsize=(11, 6.2),
        title="stride를 줄이면 새 데이터가 늘어날까?",
        subtitle=(f"조건: max_length {L}, batch_size {BATCH_SIZE} 고정, 같은 학습 텍스트   |   막대 = 1 epoch에 모델이 보는 토큰 수\n"
                  "파랑: 새 토큰(원본)   회색: 같은 토큰을 다시 보는 부분   |   아래: 만들어지는 입력 시퀀스 수와 배치 수"),
    )
    ax.bar(xs, new_tok, width=0.56, color=BLUE, zorder=2)
    ax.bar(xs, repeat, width=0.56, bottom=new_tok, color=GRAY, zorder=2)
    for x, n, rp, pr in zip(xs, new_tok, repeat, processed):
        ax.text(x, n / 2, f"새 토큰\n{n:.2f}백만", ha="center", va="center", fontsize=10.5,
                color="white", fontweight="bold")
        top = f"원본의 {pr / n:.2g}배"
        if rp > 0.6:
            ax.text(x, n + rp / 2, f"반복\n{rp:.2f}백만", ha="center", va="center", fontsize=10.5,
                    color="white", fontweight="bold")
        elif rp > 0.05:
            top += f"\n(반복 {rp:.2f}백만)"
        ax.text(x, pr + 0.08, top, ha="center", va="bottom", fontsize=11, color=TEXT)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontweight="bold", fontsize=11, color=TEXT)
    ax.set_ylabel("토큰 수 (백만)")
    ax.set_ylim(0, max(processed) * 1.15)
    ax.set_xlabel("stride (오른쪽일수록 겹침이 많음)")
    style_axis(ax)
    finish_figure(fig)
    save_figure(fig, path)


def main():
    set_korean_font()
    if not LM_TRAIN_PATH.exists():
        raise SystemExit(f"데이터가 없습니다: {LM_TRAIN_PATH}")

    L, source = chosen_max_length()
    print(f"max_length = {L} (출처: {source})")

    base_tok = load_tokenizer()
    tok = CachedTokenizer(base_tok)

    full_text = LM_TRAIN_PATH.read_text(encoding="utf-8")
    light_text = full_text[:LIGHT_CHARS]
    print("텍스트 인코딩 중 (전체 텍스트는 수십 초 걸립니다)...")
    tok.encode(light_text)
    tok.encode(full_text)

    rows_full, rows_light = [], []
    for ratio in STRIDE_RATIOS:
        stride = max(1, int(L * ratio))
        for name, text, bucket in (("full", full_text, rows_full), ("light", light_text, rows_light)):
            m = measure(text, tok, L, stride)
            bucket.append({"corpus": name, "max_length": L, "stride": stride, "stride_ratio": ratio, **m})
        f, li = rows_full[-1], rows_light[-1]
        print(
            f"stride={stride:3d}  시퀀스(full/light)={f['samples']:,}/{li['samples']:,}  "
            f"중복={f['overlap_tokens']}(실측 {f['overlap_tokens_measured']})  "
            f"중복비율={f['duplicate_token_ratio'] * 100:.1f}%  "
            f"평균등장={f['avg_uses_per_token']:.2f}×  "
            f"step/epoch(light)={li['steps_per_epoch']}  "
            f"메모리(full)={f['dataset_tensor_MB']:.1f}MB"
        )

    print("\n[교차] max_length × stride 16개 조합 측정 중...")
    cross_rows = measure_cross(full_text, light_text, tok)
    for r in cross_rows:
        if r["train_cell"]:
            print(f"  {r['train_cell']} {r['max_length']}/{r['stride']}: "
                  f"시퀀스(light)={r['light_samples']:,}  step/epoch={r['light_steps_per_epoch']}")

    print("\n[기준선] 개수만 세는 모델의 loss 계산 중...")
    val_ids = tok.encode(LM_VAL_PATH.read_text(encoding="utf-8"))
    baseline_rows = ngram_baselines(tok.encode(full_text), val_ids, len(base_tok.id_to_token))
    for r in baseline_rows:
        print(f"  {r['model']:<10} train={r['train_loss']:.3f}  val={r['val_loss']:.3f}  gap={r['gap']:+.3f}")

    base_full = rows_full[-1]["tokens_processed_per_epoch"]
    for r in rows_full + rows_light:
        base = base_full if r["corpus"] == "full" else rows_light[-1]["tokens_processed_per_epoch"]
        r["epoch_cost_vs_no_overlap"] = round(r["tokens_processed_per_epoch"] / base, 3)

    results = {
        "experiment": "E3 stride (사전 실험: 데이터 구성)",
        "fixed": {
            "tokenizer": "experiments/e1_report/tokenizer.json",
            "vocab_size": len(base_tok.id_to_token),
            "max_length": L, "max_length_source": source,
            "batch_size": BATCH_SIZE, "light_chars": LIGHT_CHARS,
            "val_stride_rule": "검증 데이터는 stride = max_length 고정",
        },
        "default_stride": L,
        "training_candidates": [L // 2, L // 4],
        "rows": rows_full + rows_light,
        "cross_rows": cross_rows,
        "ngram_baselines": baseline_rows,
        "not_measured_yet": [
            "Training / Validation Loss (stride별)",
            "train-val loss 격차 = 중복 데이터로 인한 과적합 여부",
            "같은 학습 시간(또는 같은 처리 토큰 수) 기준 성능 비교",
        ],
        "environment": environment_info(),
    }
    save_json(results, REPORT_DIR / "e3_results.json")
    save_csv(rows_full + rows_light, REPORT_DIR / "e3_stride_results.csv")
    plot(rows_full, rows_light, L, REPORT_DIR / "e3_stride.png")
    plot_repeat(rows_full, L, REPORT_DIR / "e3_repeat.png")
    save_csv(cross_rows, REPORT_DIR / "e3_cross_results.csv")
    save_csv(baseline_rows, REPORT_DIR / "e3_ngram_baseline.csv")
    plot_cross(cross_rows, REPORT_DIR / "e3_cross.png")


if __name__ == "__main__":
    main()
