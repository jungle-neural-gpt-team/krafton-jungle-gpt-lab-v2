# -*- coding: utf-8 -*-
"""
E1 요약 그림 — 어휘 크기를 늘렸을 때 얻는 것(토큰 감소)과 내는 것(학습·인코딩 시간).

BPE를 다시 학습하지 않고, e1_tokenizer.py가 저장한 결과 JSON만 읽어 그림 한 장을 만든다.

실행 (프로젝트 루트, e1_tokenizer 실행 후)
    python -m experiments.e1_summary_plot

입력:  experiments/e1_report/e1_tokenizer_results.json
출력:  experiments/e1_report/e1_summary.png
"""

import json


from experiments._common import (
    BLUE, HERE, ORANGE, finish_figure, hbars, question_figure, save_figure,
    set_korean_font,
)

REPORT_DIR = HERE / "e1_report"
RESULTS = REPORT_DIR / "e1_tokenizer_results.json"

# 위에서부터 그릴 순서: (학습 텍스트, 어휘 크기, 라벨)
ORDER = [
    (5_000, 300, "5,000자 · 어휘 300 (Smoke)"),
    (5_000, 1000, "5,000자 · 어휘 1,000"),
    (100_000, 300, "100,000자 · 어휘 300"),
    (100_000, 1000, "100,000자 · 어휘 1,000 (Light)"),
]


def main():
    set_korean_font()
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))
    by_key = {(r["text_chars"], r["vocab_size"]): r for r in rows}
    picked = [by_key[(t, v)] for t, v, _ in ORDER]
    labels = [label for _, _, label in ORDER]
    colors = [ORANGE if v == 300 else BLUE for _, v, _ in ORDER]
    n = picked[0]["review_count"]

    fig, axes = question_figure(
        ncols=3, figsize=(16, 4.6), sharey=True,
        title="어휘를 늘리면 무엇을 얻고, 무엇을 내야 할까?",
        subtitle=f"데이터: 같은 검증 리뷰 {n:,}개   |   색: 주황 = 어휘 300, 파랑 = 어휘 1,000   |   시간: 1회 측정값",
    )

    tokens = [r["avg_tokens_per_review"] for r in picked]
    hbars(axes[0], labels, tokens, [f"{v:.1f}개" for v in tokens], color=colors,
          xlabel="리뷰당 평균 토큰 수 (개)", panel_title="얻는 것: 리뷰당 토큰 수")

    train = [r["train_seconds"] for r in picked]
    hbars(axes[1], labels, train, [f"{v:.2f}초" for v in train], color=colors,
          xlabel="BPE 학습 시간 (초)", panel_title="내는 것 ①: BPE 학습 시간")

    enc = [r["encode_optimized_seconds"] for r in picked]
    hbars(axes[2], labels, enc, [f"{v:.2f}초" for v in enc], color=colors,
          xlabel=f"리뷰 {n:,}개 인코딩 시간 (초)", panel_title="내는 것 ②: 인코딩 시간")

    finish_figure(fig)
    save_figure(fig, REPORT_DIR / "e1_summary.png")


if __name__ == "__main__":
    main()
