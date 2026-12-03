# -*- coding: utf-8 -*-
"""
E2·E3 사전 실험 공통 유틸리티.

- 한글 폰트 / 그래프 스타일 (E1과 동일한 톤)
- JSON / CSV 저장
- E1에서 저장한 토크나이저 로드
- CachedTokenizer: 같은 텍스트를 여러 번 인코딩하지 않도록 결과를 캐시한다.
  GPTDatasetV1은 생성될 때마다 tokenizer.encode(txt)를 호출하므로,
  sweep에서 같은 텍스트로 16번 Dataset을 만들면 인코딩도 16번 일어난다.
  캐시는 인코딩 결과를 바꾸지 않고 시간만 줄인다.
"""

import csv
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager

from src.bpe_fast import FastBPETokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"

# E1 결과물: 라이트 조건(100,000자 / vocab 1,000)으로 학습한 토크나이저
TOKENIZER_PATH = HERE / "e1_report" / "tokenizer.json"

# 공통 데이터
LM_TRAIN_PATH = DATA / "nsmc_lm_train.txt"            # GPT 사전 학습용 연속 텍스트
LM_VAL_PATH = DATA / "nsmc_lm_val.txt"
CLS_TRAIN_PATH = DATA / "nsmc_sentiment_train.jsonl"  # Day 8 감성 분류 데이터
CLS_VAL_PATH = DATA / "nsmc_sentiment_val.jsonl"

LIGHT_CHARS = 100_000   # src/configs.py LIGHT_DATA["chars"]

# 그래프 색 (dataviz 기본 팔레트, 라이트 모드)
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
GRAY = "#9c9c9c"
LIGHT_GRAY = "#d9d9d9"
TEXT = "#191919"
TEXT_2 = "#666666"


# --------------------------------------------------
# 폰트 / 스타일
# --------------------------------------------------

def set_korean_font():
    """설치된 한글 폰트를 찾아 적용한다. (macOS → Linux 순)"""

    candidates = [
        "Apple SD Gothic Neo",
        "AppleGothic",
        "Arial Unicode MS",
        "Noto Sans CJK KR",
        "Noto Sans KR",
        "NanumGothic",
        "Malgun Gothic",
    ]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    else:
        print("[경고] 한글 폰트를 찾지 못했습니다. 그래프의 한글이 깨질 수 있습니다.")

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
    })


def style_axis(ax):
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.25)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#CCCCCC")
    ax.tick_params(axis="both", length=0, pad=6)


def save_figure(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"그래프 저장: {path.relative_to(ROOT)}")


# --------------------------------------------------
# 저장
# --------------------------------------------------

def save_json(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON 저장: {path.relative_to(ROOT)}")


def save_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV 저장: {path.relative_to(ROOT)}")


def environment_info() -> dict:
    import torch

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }


# --------------------------------------------------
# 토크나이저 / 데이터
# --------------------------------------------------

def load_tokenizer() -> FastBPETokenizer:
    """E1 토크나이저를 최적화 버전으로 불러온다. 인코딩 결과는 과제 버전(src/bpe.py)과 같다."""
    if not TOKENIZER_PATH.exists():
        raise SystemExit(
            f"토크나이저가 없습니다: {TOKENIZER_PATH}\n"
            "먼저 python -m experiments.e1_tokenizer 를 실행하세요."
        )
    tok = FastBPETokenizer()
    tok.load(TOKENIZER_PATH)
    return tok


class CachedTokenizer:
    """encode 결과를 텍스트별로 캐시하는 얇은 래퍼. decode 등은 원본에 위임."""

    def __init__(self, tokenizer):
        self._tok = tokenizer
        self._cache: dict[int, list[int]] = {}
        self.last_encode_seconds = 0.0

    def encode(self, text, *args, **kwargs):
        key = hash((text, args, tuple(sorted(kwargs.items()))))
        if key not in self._cache:
            start = time.perf_counter()
            self._cache[key] = self._tok.encode(text, *args, **kwargs)
            self.last_encode_seconds = time.perf_counter() - start
        return self._cache[key]

    def __getattr__(self, name):
        return getattr(self._tok, name)


def load_cls_texts(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f if line.strip()]


def percentile(sorted_values: list[int], q: float) -> int:
    """nearest-rank 백분위수 (q: 0~100)."""
    import math

    if not sorted_values:
        return 0
    k = max(0, min(len(sorted_values) - 1, math.ceil(q / 100 * len(sorted_values)) - 1))
    return sorted_values[k]


# --------------------------------------------------
# PR #6 형식 그림: 왼쪽 위 질문 제목 + 조건 부제 + 값 라벨
# --------------------------------------------------

def question_figure(ncols=1, figsize=(9, 4.5), title="", subtitle="", **kwargs):
    """왼쪽 위에 질문(제목)과 조건(부제)을 단 그림. 결론은 제목에 쓰지 않는다.

    위치는 그림 위쪽에서 인치 단위로 고정한다. 그린 뒤 finish_figure()를 호출한다.
    """
    fig, axes = plt.subplots(1, ncols, figsize=figsize, **kwargs)
    h = figsize[1]
    fig.text(0.012, 1 - 0.12 / h, title, ha="left", va="top", fontsize=17, fontweight="bold", color=TEXT)
    if subtitle:
        fig.text(0.012, 1 - 0.55 / h, subtitle, ha="left", va="top", fontsize=11.5, color="#444444")
    extra = 0.25 * subtitle.count("\n") if subtitle else 0
    fig._top_reserved = 1 - ((0.95 + extra) if subtitle else 0.6) / h
    return fig, axes


def finish_figure(fig):
    fig.tight_layout(rect=(0, 0, 1, fig._top_reserved))


def hbars(ax, labels, values, value_texts, color=BLUE, xlabel="", xmax=None, panel_title=""):
    """가로 막대 + 막대 끝 값 라벨. 위에서부터 labels 순서대로 그린다."""
    ys = list(range(len(labels)))
    bars = ax.barh(ys, values, height=0.62, color=color)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontweight="bold", color=TEXT, fontsize=10.5)
    if not ax.yaxis_inverted():   # sharey로 묶인 축은 한 번만 뒤집는다
        ax.invert_yaxis()
    ax.bar_label(bars, labels=value_texts, padding=6, fontsize=10, color=TEXT)
    if xmax is None:
        xmax = max(values) * 1.32 if max(values) > 0 else 1
    ax.set_xlim(0, xmax)
    if xmax >= 10_000:
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel(xlabel)
    if panel_title:
        ax.set_title(panel_title, loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#CCCCCC")
    ax.tick_params(axis="both", length=0, pad=6)
    return bars
