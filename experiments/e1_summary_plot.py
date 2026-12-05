# -*- coding: utf-8 -*-
"""
E1 요약 그림 — 어휘 크기를 늘렸을 때 얻는 것과 내는 것을 그림 두 장으로 나눠 그린다.

- e1_gain.png : 얻는 것 — 리뷰당 평균 토큰 수
- e1_cost.png : 내는 것 — BPE 학습 시간(위), 인코딩 시간(아래)

BPE를 다시 학습하지 않고, e1_tokenizer.py가 저장한 결과 JSON만 읽는다.

실행 (프로젝트 루트, e1_tokenizer 실행 후)
    python -m experiments.e1_summary_plot

입력:  experiments/e1_report/e1_tokenizer_results.json
출력:  experiments/e1_report/e1_gain.png, experiments/e1_report/e1_cost.png
"""

import json

from experiments._common import (
    BLUE, HERE, ORANGE, TEXT, finish_figure, question_figure, save_figure,
    set_korean_font,
)

REPORT_DIR = HERE / "e1_report"
RESULTS = REPORT_DIR / "e1_tokenizer_results.json"

TEXTS = [5_000, 100_000]                      # x축 묶음: 학습 텍스트 길이
GROUP_LABELS = ["학습 텍스트 5,000자", "학습 텍스트 100,000자\n(Light 데이터)"]
VOCABS = [(300, ORANGE, "어휘 300"), (1000, BLUE, "어휘 1,000")]
RED = "#d62728"
WIDTH = 0.34


def style(ax, ylabel):
    ax.set_ylabel(ylabel, fontweight="bold", color=TEXT)
    ax.set_xticks(range(len(TEXTS)))
    ax.set_xticklabels(GROUP_LABELS, fontweight="bold", color=TEXT, fontsize=11)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#CCCCCC")
    ax.tick_params(axis="both", length=0, pad=6)


def grouped_bars(ax, by_key, field, fmt):
    """학습 텍스트별로 어휘 300(주황)·1,000(파랑) 막대를 나란히 그린다."""
    tops = {}
    for j, (vocab, color, label) in enumerate(VOCABS):
        xs = [i + (j - 0.5) * WIDTH for i in range(len(TEXTS))]
        vals = [by_key[(t, vocab)][field] for t in TEXTS]
        bars = ax.bar(xs, vals, width=WIDTH * 0.92, color=color, label=label)
        ax.bar_label(bars, labels=[fmt(v) for v in vals], padding=4, fontsize=10.5, color=TEXT)
        for i, (x, v) in enumerate(zip(xs, vals)):
            tops[(i, vocab)] = (x, v)
    return tops


def annotate_change(ax, tops, i, text, ymax):
    """같은 학습 텍스트의 두 막대 위에 괄호선을 긋고, 어휘 300 → 1,000 변화를 빨간 글씨로 적는다."""
    (x0, v0), (x1, v1) = tops[(i, 300)], tops[(i, 1000)]
    y = max(v0, v1) + ymax * 0.14
    tick = ymax * 0.03
    ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick], color=RED, lw=1.4)
    ax.text((x0 + x1) / 2, y + ymax * 0.02, text, ha="center", va="bottom", color=RED,
            fontsize=13, fontweight="bold")


def plot_gain(by_key, n):
    fig, ax = question_figure(
        figsize=(9, 5.4),
        title="어휘를 늘리면 리뷰 하나가 몇 토큰으로 줄어들까?",
        subtitle=f"데이터: 같은 검증 리뷰 {n:,}개   |   색: 주황 = 어휘 300, 파랑 = 어휘 1,000   |   시작·종료 토큰 제외",
    )
    tops = grouped_bars(ax, by_key, "avg_tokens_per_review", lambda v: f"{v:.1f}개")
    ymax = max(v for _, v in tops.values())
    for i in range(len(TEXTS)):
        a, b = tops[(i, 300)][1], tops[(i, 1000)][1]
        annotate_change(ax, tops, i, f"300 → 1,000: −{(1 - b / a) * 100:.0f}%", ymax)
    ax.set_ylim(0, ymax * 1.42)
    style(ax, "리뷰당 평균 토큰 수 (개)")
    ax.legend(loc="upper center", frameon=False, fontsize=11)
    finish_figure(fig)
    save_figure(fig, REPORT_DIR / "e1_gain.png")


def plot_cost(by_key, n):
    fig, axes = question_figure(
        nrows=2, figsize=(9, 8.4), sharex=True,
        title="그 대가로 시간은 얼마나 더 들까?",
        subtitle="BPE 학습: 학습 텍스트에서 병합 규칙을 만드는 시간   |   인코딩: 리뷰를 토큰으로 바꾸는 시간\n"
                 f"코드: 과제 버전 src/bpe.py   |   색: 주황 = 어휘 300, 파랑 = 어휘 1,000   |   시간: 1회 측정값",
    )
    panels = [
        (axes[0], "train_seconds", "BPE 학습 시간 (초)", "BPE 학습 (한 번 학습해 저장)"),
        (axes[1], "encode_seconds", f"리뷰 {n:,}개 인코딩 시간 (초)", f"인코딩 (리뷰 {n:,}개)"),
    ]
    for ax, field, ylabel, panel_title in panels:
        tops = grouped_bars(ax, by_key, field, lambda v: f"{v:.2f}초")
        ymax = max(v for _, v in tops.values())
        for i in range(len(TEXTS)):
            a, b = tops[(i, 300)][1], tops[(i, 1000)][1]
            annotate_change(ax, tops, i, f"300 → 1,000: 약 {b / a:.0f}배", ymax)
        ax.set_ylim(0, ymax * 1.42)
        style(ax, ylabel)
        ax.set_title(panel_title, loc="left", fontsize=12.5, fontweight="bold", color=TEXT)
    axes[0].legend(loc="upper left", frameon=False, fontsize=11)
    finish_figure(fig)
    save_figure(fig, REPORT_DIR / "e1_cost.png")


def main():
    set_korean_font()
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))
    by_key = {(r["text_chars"], r["vocab_size"]): r for r in rows}
    n = rows[0]["review_count"]
    plot_gain(by_key, n)
    plot_cost(by_key, n)


if __name__ == "__main__":
    main()
