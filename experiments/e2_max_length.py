# -*- coding: utf-8 -*-
"""
E2 사전 실험 — max_length가 데이터 구성과 연산 비용에 미치는 영향.

핵심 질문
---------
max_length(= 모델 context_length)의 초기값을 어떻게 정할 것인가?
→ 고정한 토크나이저(E1, vocab 1,000)로 실제 리뷰의 토큰 길이 분포를 보고,
  후보별로 "얼마나 담기는지 / 얼마나 버리는지 / 얼마나 낭비하는지 / 얼마나 비싼지"를 비교한다.

고정 조건
---------
- 토크나이저: experiments/e1_report/tokenizer.json (라이트: 100,000자 / vocab 1,000)
- vocab_size는 바꾸지 않는다. (E1에서 결정, 비교 대상 아님)
- stride = max_length (중복 없음) — stride는 E3에서 따로 본다.
- batch_size = 8 (LIGHT_TRAIN) — epoch당 step 수 계산에만 사용

사용 코드: src/bpe.py, src/dataset.py 만 사용한다. (model.py·attention.py·train.py 미사용)

변경 변수
---------
max_length: 32 / 64 / 128 / 256

지금 측정하는 것 (✅)
--------------------
A. 감성 분류 리뷰(Day 8 입력)의 토큰 길이 분포와 백분위수
B. 후보별 리뷰 수용률, 잘리는 토큰 비율, padding 비율 (NSMCDataset은 max_length로 자르고 pad를 붙인다)
C. GPT 사전 학습 데이터셋(GPTDatasetV1, stride=max_length)의 입력 시퀀스 수·epoch당 학습 횟수·버려지는 꼬리 토큰,
   Dataset 생성 시간·텐서 메모리

아직 측정할 수 없는 것 (⏸ 모델/학습 구현 후)
------------------------------------------
- Training / Validation Loss, 검증 정확도
- 모델 쪽 비용: 파라미터 수, attention 연산 시간·메모리, 학습 시간

실행 (프로젝트 루트)
--------------------
    python -m experiments.e2_max_length

결과 파일 (experiments/e2_report/)
---------------------------------
e2_results.json, e2_max_length_results.csv,
e2_length_distribution.png, e2_tradeoff.png
"""

import statistics
import time

from experiments._common import (
    BLUE, CLS_TRAIN_PATH, CLS_VAL_PATH, GRAY, HERE, LIGHT_CHARS,
    LM_TRAIN_PATH, ORANGE, TEXT_2, CachedTokenizer, environment_info,
    finish_figure, hbars, load_cls_texts, load_tokenizer, percentile,
    question_figure, save_csv, save_figure, save_json, set_korean_font,
    style_axis,
)
from matplotlib.patches import Ellipse

from src.dataset import GPTDatasetV1

REPORT_DIR = HERE / "e2_report"

MAX_LENGTHS = [32, 64, 128, 256]
BATCH_SIZE = 8       # LIGHT_TRAIN (step 수 계산용)
COVERAGE_TARGET = 0.99   # 선정 기준: 검증 리뷰의 99% 이상을 자르지 않는 가장 작은 값


# --------------------------------------------------
# A·B. 리뷰 길이 분포 / 수용률
# --------------------------------------------------

def length_stats(lengths: list[int]) -> dict:
    s = sorted(lengths)
    return {
        "count": len(s),
        "mean": round(statistics.mean(s), 2),
        "median": percentile(s, 50),
        "p90": percentile(s, 90),
        "p95": percentile(s, 95),
        "p99": percentile(s, 99),
        "p99_9": percentile(s, 99.9),
        "max": s[-1],
    }


def coverage_for(lengths: list[int], L: int) -> dict:
    n = len(lengths)
    total = sum(lengths)
    fits = sum(1 for x in lengths if x <= L)
    cut = [x - L for x in lengths if x > L]
    kept = sum(min(x, L) for x in lengths)
    return {
        "reviews_fit": fits,
        "coverage": fits / n,
        "truncated_reviews": n - fits,
        "truncated_token_ratio": sum(cut) / total,
        "avg_tokens_cut_when_truncated": (sum(cut) / len(cut)) if cut else 0.0,
        # NSMCDataset: 모든 리뷰를 max_length로 자르고 pad로 채운다 → 배치 안의 pad 비율
        "padding_ratio": 1 - kept / (n * L),
    }


# --------------------------------------------------
# C. 사전 학습 데이터셋 (stride = max_length)
# --------------------------------------------------

def lm_dataset_stats(text: str, tokenizer: CachedTokenizer, L: int) -> dict:
    start = time.perf_counter()
    ds = GPTDatasetV1(text, tokenizer, max_length=L, stride=L)
    build = time.perf_counter() - start

    n_tokens = len(tokenizer.encode(text))
    samples = len(ds)
    used = samples * L
    tensor_bytes = sum(t.numel() * t.element_size() for t in ds.input_ids + ds.target_ids)
    return {
        "total_tokens": n_tokens,
        "samples": samples,
        "steps_per_epoch": samples // BATCH_SIZE,   # drop_last=True
        "tokens_in_inputs": used,
        "tail_tokens_dropped": n_tokens - used,
        "dataset_build_seconds": round(build, 4),
        "dataset_tensor_MB": round(tensor_bytes / 2**20, 3),
    }


# --------------------------------------------------
# 그래프
# --------------------------------------------------

def plot_distribution(val_lengths, stats, rows, path):
    """질문: 리뷰는 실제로 몇 토큰일까?"""
    fig, ax = question_figure(
        figsize=(11, 4.8),
        title="리뷰는 실제로 몇 토큰일까?",
        subtitle=(f"데이터: 감성 분류 검증 리뷰 {stats['count']:,}개 (vocab 1,000)   |   "
                  "회색 점선: max_length 후보   |   주황 실선: 중앙값 / p95 / p99"),
    )
    cap = 200
    ax.hist([min(x, cap) for x in val_lengths], bins=range(0, cap + 2, 2),
            color=BLUE, edgecolor="white", linewidth=0.4)
    top = ax.get_ylim()[1]
    for L in MAX_LENGTHS:
        if L <= cap:
            ax.axvline(L, color=GRAY, linestyle="--", linewidth=1)
            ax.text(L + 1.5, top * 0.98, f"{L}칸", color=TEXT_2, va="top", fontsize=10)
    labels = {}
    for key, height in (("median", 0.62), ("p95", 0.62), ("p99", 0.62)):
        x = stats[key]
        ax.axvline(x, color=ORANGE, linewidth=1.5)
        name = "중앙값" if key == "median" else key
        labels[key] = ax.text(x - 1.5, top * height, f"{name} = {x}토큰", color=TEXT_2, va="top",
                              ha="right", fontsize=10,
                              bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    # max_length 선정 기준(p99)을 빨간 동그라미로 강조
    fig.canvas.draw()
    box = labels["p99"].get_window_extent().transformed(ax.transData.inverted())
    ax.add_patch(Ellipse(((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2),
                         width=(box.x1 - box.x0) * 1.35, height=(box.y1 - box.y0) * 2.4,
                         fill=False, edgecolor="#ec4647", linewidth=2.5, zorder=5))
    ax.set_xlabel("리뷰당 토큰 수 (개, 200 이상은 200에 합산)")
    ax.set_ylabel("리뷰 수 (개)")
    style_axis(ax)
    finish_figure(fig)
    save_figure(fig, path)


def plot_tradeoff(rows, chosen, path):
    """질문: 몇 칸으로 잡아야 리뷰가 잘리지 않고, 그 대가는 얼마일까?"""
    labels = [f"{r['max_length']}칸" for r in rows]
    fig, axes = question_figure(
        ncols=2, figsize=(13, 4.4), sharey=True,
        title="max_length를 몇 칸으로 잡아야 할까?",
        subtitle="데이터: 감성 분류 검증 리뷰 11,999개   |   방식: max_length보다 긴 리뷰는 자르고, 남는 칸은 pad로 채움 (NSMCDataset)",
    )
    cov = [r["val_coverage"] * 100 for r in rows]
    fits = [r["val_reviews_fit"] for r in rows]
    hbars(axes[0], labels, cov, [f"{c:.1f}%  ({f:,}개)" for c, f in zip(cov, fits)],
          xmax=130, xlabel="리뷰 전체가 들어가는 비율 (%)",
          panel_title="리뷰가 잘리지 않는 비율")
    pad = [r["val_padding_ratio"] * 100 for r in rows]
    hbars(axes[1], labels, pad, [f"{p:.1f}%" for p in pad], color=GRAY,
          xmax=115, xlabel="배치 안에서 pad가 차지하는 비율 (%)",
          panel_title="그 대신 늘어나는 pad 비율")
    for ax in axes:
        ax.set_xticks(range(0, 101, 20))
    finish_figure(fig)
    save_figure(fig, path)


# --------------------------------------------------
# main
# --------------------------------------------------

def main():
    set_korean_font()
    for p in (CLS_TRAIN_PATH, CLS_VAL_PATH, LM_TRAIN_PATH):
        if not p.exists():
            raise SystemExit(f"데이터가 없습니다: {p}\n먼저 python download_data.py 를 실행하세요.")

    base_tok = load_tokenizer()
    tok = CachedTokenizer(base_tok)
    print(f"토크나이저 어휘 수: {len(base_tok.id_to_token)}")

    # A. 리뷰 길이 분포
    print("\n[A] 감성 분류 리뷰 인코딩 중...")
    t0 = time.perf_counter()
    val_texts = load_cls_texts(CLS_VAL_PATH)
    train_texts = load_cls_texts(CLS_TRAIN_PATH)
    val_lengths = [len(base_tok.encode(t)) for t in val_texts]
    train_lengths = [len(base_tok.encode(t)) for t in train_texts]
    print(f"  검증 {len(val_lengths):,}개 / 학습 {len(train_lengths):,}개 ({time.perf_counter() - t0:.1f}s)")
    val_stats = length_stats(val_lengths)
    train_stats = length_stats(train_lengths)
    print(f"  검증 길이: {val_stats}")

    # C. 사전 학습 텍스트
    full_text = LM_TRAIN_PATH.read_text(encoding="utf-8")
    light_text = full_text[:LIGHT_CHARS]
    print("\n[C] 사전 학습 텍스트 인코딩 중 (전체 텍스트는 수십 초 걸립니다)...")
    tok.encode(light_text)
    tok.encode(full_text)
    print(f"  전체 텍스트 인코딩 {tok.last_encode_seconds:.1f}s")

    rows = []
    print("\n[결과]")
    for L in MAX_LENGTHS:
        val_cov = coverage_for(val_lengths, L)
        train_cov = coverage_for(train_lengths, L)
        light = lm_dataset_stats(light_text, tok, L)
        full = lm_dataset_stats(full_text, tok, L)
        row = {
            "max_length": L,
            "val_coverage": round(val_cov["coverage"], 5),
            "val_reviews_fit": val_cov["reviews_fit"],
            "val_truncated_reviews": val_cov["truncated_reviews"],
            "val_truncated_token_ratio": round(val_cov["truncated_token_ratio"], 5),
            "val_avg_tokens_cut_when_truncated": round(val_cov["avg_tokens_cut_when_truncated"], 2),
            "val_padding_ratio": round(val_cov["padding_ratio"], 5),
            "train_coverage": round(train_cov["coverage"], 5),
            "train_truncated_token_ratio": round(train_cov["truncated_token_ratio"], 5),
            "light_samples": light["samples"],
            "light_steps_per_epoch": light["steps_per_epoch"],
            "light_tail_tokens_dropped": light["tail_tokens_dropped"],
            "full_samples": full["samples"],
            "full_steps_per_epoch": full["steps_per_epoch"],
            "full_tail_tokens_dropped": full["tail_tokens_dropped"],
            "full_dataset_build_seconds": full["dataset_build_seconds"],
            "full_dataset_tensor_MB": full["dataset_tensor_MB"],
        }
        rows.append(row)
        print(
            f"L={L:3d}  수용률={row['val_coverage'] * 100:6.2f}%  "
            f"잘린토큰={row['val_truncated_token_ratio'] * 100:5.2f}%  "
            f"padding={row['val_padding_ratio'] * 100:5.1f}%  "
            f"시퀀스(light/full)={light['samples']:,}/{full['samples']:,}  "
            f"step/epoch(light)={light['steps_per_epoch']}"
        )

    eligible = [r["max_length"] for r in rows if r["val_coverage"] >= COVERAGE_TARGET]
    chosen = eligible[0] if eligible else MAX_LENGTHS[-1]
    print(f"\n데이터 기준 선정 max_length = {chosen} "
          f"(검증 리뷰 수용률 ≥ {COVERAGE_TARGET:.0%}인 가장 작은 후보)")

    results = {
        "experiment": "E2 max_length (사전 실험: 데이터·비용)",
        "fixed": {
            "tokenizer": "experiments/e1_report/tokenizer.json",
            "vocab_size": len(base_tok.id_to_token),
            "stride": "= max_length",
            "batch_size": BATCH_SIZE,
            "code_used": ["src/bpe.py", "src/dataset.py"],
            "light_chars": LIGHT_CHARS,
        },
        "selection_rule": f"검증 리뷰 수용률 >= {COVERAGE_TARGET} 인 가장 작은 후보",
        "chosen_max_length": chosen,
        "length_stats": {"cls_val": val_stats, "cls_train": train_stats},
        "lm_total_tokens": {
            "light": len(tok.encode(light_text)),
            "full": len(tok.encode(full_text)),
        },
        "rows": rows,
        "not_measured_yet": [
            "Training Loss / Validation Loss (GPTModel·calc_loss_batch 구현 후)",
            "모델 쪽 비용: 파라미터 수, attention 연산 시간·메모리, 학습 시간 (model.py 구현 후)",
            "검증 정확도 (Day 8 감성 분류 미세 튜닝 후)",
        ],
        "environment": environment_info(),
    }

    save_json(results, REPORT_DIR / "e2_results.json")
    save_csv(rows, REPORT_DIR / "e2_max_length_results.csv")
    plot_distribution(val_lengths, val_stats, rows, REPORT_DIR / "e2_length_distribution.png")
    plot_tradeoff(rows, chosen, REPORT_DIR / "e2_tradeoff.png")


if __name__ == "__main__":
    main()
