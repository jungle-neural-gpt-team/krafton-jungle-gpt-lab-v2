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
e3_results.json, e3_stride_results.csv, e3_stride.png,
e3_cross_results.csv, e3_cross.png
"""

import json
import time

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

from experiments._common import (
    GRAY, HERE, LIGHT_CHARS, LM_TRAIN_PATH, TEXT, CachedTokenizer,
    environment_info, finish_figure, hbars, load_tokenizer, question_figure,
    save_csv, save_figure, save_json, set_korean_font,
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
    """질문: 길이와 겹침을 같이 바꾸면 학습 횟수는 어떻게 달라질까?"""
    nrow, ncol = len(CROSS_MAX_LENGTHS), len(STRIDE_RATIOS)
    grid = np.zeros((nrow, ncol))
    samples = np.zeros((nrow, ncol), dtype=int)
    for r in rows:
        i = CROSS_MAX_LENGTHS.index(r["max_length"])
        j = STRIDE_RATIOS.index(r["stride_ratio"])
        grid[i, j] = r["light_steps_per_epoch"]
        samples[i, j] = r["light_samples"]

    fig, ax = question_figure(
        figsize=(11, 6.2),
        title="max_length와 stride를 같이 바꾸면 학습 횟수는 어떻게 달라질까?",
        subtitle=(f"데이터: Light 학습 텍스트 (앞 {LIGHT_CHARS:,}자)   |   칸 위: 1 epoch 동안 가중치를 고치는 횟수 (배치 하나 = 입력 시퀀스 {BATCH_SIZE}개)   |   칸 아래: 입력 시퀀스 수\n"
                  "주황 테두리 ①~④: 모델 구현 후 실제로 학습해 볼 4개 조합"),
    )
    ax.imshow(grid, cmap="Blues", norm=LogNorm(vmin=grid.min() * 0.6, vmax=grid.max() * 1.6),
              aspect="auto")
    threshold = np.sqrt(grid.min() * grid.max())
    for i in range(nrow):
        for j in range(ncol):
            color = "white" if grid[i, j] > threshold * 1.6 else TEXT
            ax.text(j, i - 0.08, f"{int(grid[i, j]):,}회", ha="center", va="center",
                    fontsize=12, fontweight="bold", color=color)
            ax.text(j, i + 0.22, f"시퀀스 {samples[i, j]:,}개", ha="center", va="center",
                    fontsize=9.5, color=color)
    for (L, ratio), mark in TRAIN_CELLS.items():
        i, j = CROSS_MAX_LENGTHS.index(L), STRIDE_RATIOS.index(ratio)
        ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False,
                               edgecolor="#f47230", linewidth=2.5))
        ax.text(j - 0.42, i - 0.40, mark, ha="left", va="top", fontsize=12,
                fontweight="bold", color="#f47230")

    ax.set_xticks(range(ncol))
    ax.set_xticklabels([f"stride = max_length × {RATIO_LABELS[r]}\n(같은 토큰 {1 / r:.2g}회)" for r in STRIDE_RATIOS],
                       fontsize=10.5)
    ax.set_yticks(range(nrow))
    ax.set_yticklabels([f"max_length {L}" for L in CROSS_MAX_LENGTHS],
                       fontweight="bold", color=TEXT, fontsize=10.5)
    ax.set_xlabel("stride 비율 (오른쪽일수록 겹침이 적음)")
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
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
    save_csv(cross_rows, REPORT_DIR / "e3_cross_results.csv")
    plot_cross(cross_rows, REPORT_DIR / "e3_cross.png")


if __name__ == "__main__":
    main()
