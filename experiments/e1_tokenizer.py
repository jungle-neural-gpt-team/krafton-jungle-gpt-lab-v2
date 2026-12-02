
# -*- coding: utf-8 -*-
"""
E1 실험 — vocab_size가 토큰화 효율에 미치는 영향.

목표
----
같은 NSMC 검증 리뷰를 vocab_size 300과 1,000으로 토큰화하여
어휘 크기에 따라 토큰화 효율이 어떻게 달라지는지 측정한다.

측정 항목
---------
1. 실제 어휘 수
2. 병합 수
3. 리뷰당 평균 토큰 수
4. 문자당 토큰 수
5. 학습 시간
6. 인코딩 시간
7. 디코딩 시간
8. 디코딩 후 원문 복원 여부
9. 입력창(context 32/64)에 통째로 들어가는 리뷰 수

실행 방법
---------
프로젝트 루트에서:
    python -m experiments.e1_tokenizer

결과 파일
---------
    experiments/experiments_report/e1_tokenizer_results.json
    experiments/experiments_report/e1_tokenizer.png

주의
----
- src.bpe.BPETokenizer를 그대로 재사용한다.
- src/bpe.py의 TODO를 먼저 구현하고 실행해야 한다.
- vocab_size보다 학습 텍스트 길이가 작으면 병합이 덜 일어나
  결과가 왜곡될 수 있다.
"""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch


# --------------------------------------------------
# 한글 폰트 설정
# --------------------------------------------------

def set_korean_font():
    """설치된 한글 폰트를 찾아 Matplotlib에 적용한다."""

    candidates = [
        "Apple SD Gothic Neo",
        "AppleGothic",
        "AppleMyungjo",
        "Arial Unicode MS",
    ]

    installed_fonts = {
        font.name for font in font_manager.fontManager.ttflist
    }

    for font_name in candidates:
        if font_name in installed_fonts:
            plt.rcParams["font.family"] = font_name
            print(f"한글 폰트 적용: {font_name}")
            break
    else:
        raise RuntimeError(
            "사용 가능한 한글 폰트를 찾지 못했습니다. "
            "Apple SD Gothic Neo 또는 AppleGothic 설치 여부를 확인하세요."
        )

    plt.rcParams["axes.unicode_minus"] = False


set_korean_font()


# --------------------------------------------------
# 경로 및 모듈 설정
# --------------------------------------------------

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_DATA = _ROOT / "data"
_SRC = _ROOT / "src"

from src.bpe import BPETokenizer  # noqa: E402


# --------------------------------------------------
# 실험 설정
# --------------------------------------------------

N_REVIEWS = 2000

CONTEXTS = (32, 64)

# (조건명, 학습 텍스트 길이, vocab_size)
CONDITIONS = [
    ("스모크", 5_000, 300),
    ("짧은 텍스트·큰 어휘 크기", 5_000, 1000),
    ("긴 텍스트·작은 어휘 크기", 100_000, 300),
    ("라이트", 100_000, 1000),
]


# --------------------------------------------------
# 데이터 로드
# --------------------------------------------------

def load_corpora(train_path: Path, val_path: Path):
    """학습 텍스트와 검증 리뷰를 읽는다."""

    text = train_path.read_text(encoding="utf-8")
    reviews = val_path.read_text(encoding="utf-8").splitlines()

    return text, reviews[:N_REVIEWS]


# --------------------------------------------------
# 토크나이저 학습
# --------------------------------------------------

def train_tokenizer(vocab_size: int, corpus: str):
    """토크나이저 학습 및 학습 시간 측정."""

    tokenizer = BPETokenizer(vocab_size=vocab_size)

    start = time.perf_counter()
    tokenizer.train(corpus)
    train_seconds = time.perf_counter() - start

    return tokenizer, train_seconds


# --------------------------------------------------
# 실험 측정
# --------------------------------------------------
def measure(
    condition_name: str,
    vocab_size: int,
    corpus: str,
    reviews: list[str],
):
    """한 실험 조건의 측정 항목을 수집한다."""

    tokenizer, train_seconds = train_tokenizer(vocab_size, corpus)

    # 1. 기존 인코딩 시간
    encode_start = time.perf_counter()

    encoded_reviews = [
        tokenizer.encode(review)
        for review in reviews
    ]

    encode_seconds = time.perf_counter() - encode_start

    # 2. 최적화 인코딩 시간
    optimized_start = time.perf_counter()

    optimized_encoded_reviews = [
        tokenizer.encode_optimized(review)
        for review in reviews
    ]

    encode_optimized_seconds = (
        time.perf_counter() - optimized_start
    )

    # 3. 두 인코딩 결과 비교
    encode_matches = (
        encoded_reviews == optimized_encoded_reviews
    )

    # 리뷰별 토큰 수: 기존 인코딩 결과 기준
    token_counts = [
        len(ids)
        for ids in encoded_reviews
    ]

    # 4. 디코딩 시간
    decode_start = time.perf_counter()

    decoded_reviews = [
        tokenizer.decode(ids)
        for ids in encoded_reviews
    ]

    decode_seconds = time.perf_counter() - decode_start

    # 5. 원문 복원 여부
    decode_matches = decoded_reviews == reviews

    # 6. 실제 어휘 수와 병합 수
    vocab_found = len(tokenizer.id_to_token)
    merges = len(tokenizer.merges)

    # 7. 리뷰당 평균 토큰 수
    total_tokens = sum(token_counts)

    avg_tokens_per_review = (
        total_tokens / len(reviews)
        if reviews else 0
    )

    # 8. 문자당 토큰 수
    total_chars = sum(len(review) for review in reviews)

    tokens_per_char = (
        total_tokens / total_chars
        if total_chars else 0
    )

    # 9. 입력창 길이별 수용 리뷰 수
    fits_32 = sum(n <= 32 for n in token_counts)
    fits_64 = sum(n <= 64 for n in token_counts)

    # 10. 인코딩 속도 개선 배율
    encode_speedup = (
        encode_seconds / encode_optimized_seconds
        if encode_optimized_seconds > 0
        else 0
    )

    return {
        "name": condition_name,
        "vocab_size": vocab_size,
        "text_chars": len(corpus),
        "review_count": len(reviews),

        "vocab_found": vocab_found,
        "merges": merges,

        "train_seconds": round(train_seconds, 4),
        "encode_seconds": round(encode_seconds, 4),
        "encode_optimized_seconds": round(
            encode_optimized_seconds, 4
        ),
        "encode_speedup": round(encode_speedup, 4),
        "decode_seconds": round(decode_seconds, 4),

        "encode_matches": encode_matches,
        "decode_matches": decode_matches,

        "avg_tokens_per_review": round(
            avg_tokens_per_review, 4
        ),
        "tokens_per_char": round(
            tokens_per_char, 6
        ),

        "fits_in_context_32": fits_32,
        "fits_in_context_64": fits_64,
    }


# --------------------------------------------------
# JSON 저장
# --------------------------------------------------

def save_results(results: list[dict], path: Path) -> None:
    """실험 결과를 JSON으로 저장한다."""

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            results,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


# --------------------------------------------------
# 그래프 생성
# --------------------------------------------------

def make_plot(results: list[dict], path: Path) -> None:
    """실험 결과를 6개 그래프로 시각화한다."""

    colors = {
        300: "#3977A8",
        1000: "#E39A45",
    }

    # 실험 조건 이름
    labels = [
        "스모크\n짧은 텍스트",
        "짧은 텍스트\n큰 어휘 크기",
        "긴 텍스트\n작은 어휘 크기",
        "라이트\n긴 텍스트",
    ]

    bar_colors = [
        colors[result["vocab_size"]]
        for result in results
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(20, 12),
        layout="constrained",
    )

    # 전체 그래프 제목
    fig.suptitle(
        "E1. BPE 토큰화 효율 실험",
        fontsize=22,
        fontweight="bold",
    )

    # 공통 막대 그래프 함수
    def draw_bars(
        ax,
        values,
        title,
        ylabel,
        fmt="%.2f",
    ):
        bars = ax.bar(
            labels,
            values,
            color=bar_colors,
            width=0.62,
            edgecolor="white",
            linewidth=1.2,
        )

        ax.set_title(
            title,
            fontsize=14,
            fontweight="bold",
            pad=14,
        )

        ax.set_ylabel(
            ylabel,
            fontsize=12,
            fontweight="bold",
            labelpad=10,
        )

        ax.tick_params(axis="x", labelsize=10)
        ax.tick_params(axis="y", labelsize=10)

        for tick in ax.get_xticklabels():
            tick.set_fontweight("bold")

        for tick in ax.get_yticklabels():
            tick.set_fontweight("bold")

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.25,
        )

        ax.set_axisbelow(True)

        ax.bar_label(
            bars,
            fmt=fmt,
            padding=5,
            fontsize=11,
            fontweight="bold",
        )

        ax.margins(y=0.18)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # 1. 리뷰당 평균 토큰 수
    draw_bars(
        axes[0, 0],
        [
            r["avg_tokens_per_review"]
            for r in results
        ],
        "리뷰당 평균 토큰 수",
        "평균 토큰 수",
        "%.2f",
    )

    # 2. 문자당 토큰 수
    draw_bars(
        axes[0, 1],
        [
            r["tokens_per_char"]
            for r in results
        ],
        "문자당 토큰 수",
        "문자당 토큰 수",
        "%.4f",
    )

    # 3. 실제 어휘 수
    draw_bars(
        axes[0, 2],
        [
            r["vocab_found"]
            for r in results
        ],
        "실제 어휘 수",
        "어휘 개수",
        "%.0f",
    )

    # 4. 병합 수
    draw_bars(
        axes[1, 0],
        [
            r["merges"]
            for r in results
        ],
        "BPE 병합 횟수",
        "병합 횟수",
        "%.0f",
    )

    # 5. 학습 / 기존 인코딩 / 최적화 인코딩 / 디코딩 시간
    ax = axes[1, 1]

    x = list(range(len(results)))
    width = 0.19

    train_times = [
        r["train_seconds"]
        for r in results
    ]

    encode_times = [
        r["encode_seconds"]
        for r in results
    ]

    optimized_encode_times = [
        r["encode_optimized_seconds"]
        for r in results
    ]

    decode_times = [
        r["decode_seconds"]
        for r in results
    ]

    train_bars = ax.bar(
        [i - width * 1.5 for i in x],
        train_times,
        width,
        label="학습",
        color="#3977A8",
    )

    encode_bars = ax.bar(
        [i - width * 0.5 for i in x],
        encode_times,
        width,
        label="기존 인코딩",
        color="#E39A45",
    )

    optimized_bars = ax.bar(
        [i + width * 0.5 for i in x],
        optimized_encode_times,
        width,
        label="최적화 인코딩",
        color="#8B78B8",
    )

    decode_bars = ax.bar(
        [i + width * 1.5 for i in x],
        decode_times,
        width,
        label="디코딩",
        color="#63A68A",
    )

    ax.set_title(
        "학습·인코딩·디코딩 시간",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )

    ax.set_ylabel(
        "시간(초)",
        fontsize=12,
        fontweight="bold",
        labelpad=10,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)

    for tick in ax.get_xticklabels():
        tick.set_fontweight("bold")

    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")

    ax.legend(
        fontsize=10,
        frameon=False,
        prop={
            "weight": "bold",
            "size": 10,
        },
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    for bars in (
        train_bars,
        encode_bars,
        optimized_bars,
        decode_bars,
    ):
        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=4,
            fontsize=9,
            fontweight="bold",
        )

    ax.margins(y=0.25)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # 6. 입력 길이별 수용 리뷰 수
    ax = axes[1, 2]

    fits_32 = [
        r["fits_in_context_32"]
        for r in results
    ]

    fits_64 = [
        r["fits_in_context_64"]
        for r in results
    ]

    bars_32 = ax.bar(
        [i - width / 2 for i in x],
        fits_32,
        width,
        label="입력 길이 32",
        color="#3977A8",
    )

    bars_64 = ax.bar(
        [i + width / 2 for i in x],
        fits_64,
        width,
        label="입력 길이 64",
        color="#E39A45",
    )

    ax.set_title(
        "입력 길이별 수용 리뷰 수",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )

    ax.set_ylabel(
        "리뷰 개수",
        fontsize=12,
        fontweight="bold",
        labelpad=10,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)

    for tick in ax.get_xticklabels():
        tick.set_fontweight("bold")

    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")

    ax.legend(
        fontsize=11,
        frameon=False,
        prop={
            "weight": "bold",
            "size": 11,
        },
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    ax.bar_label(
        bars_32,
        fmt="%.0f",
        padding=4,
        fontsize=10,
        fontweight="bold",
    )

    ax.bar_label(
        bars_64,
        fmt="%.0f",
        padding=4,
        fontsize=10,
        fontweight="bold",
    )

    ax.margins(y=0.18)

    ax.set_ylim(
        bottom=0,
        top=max(
            max(fits_64 + fits_32) * 1.2
            if fits_64 or fits_32 else 1,
            1,
        ),
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 어휘 크기 범례
    vocab_legend = [
        Patch(
            facecolor=colors[300],
            label="어휘 크기 = 300",
        ),
        Patch(
            facecolor=colors[1000],
            label="어휘 크기 = 1,000",
        ),
    ]

    # 전체 범례를 그래프 하단에 배치
    fig.legend(
        handles=vocab_legend,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.035),
        ncol=2,
        frameon=False,
        fontsize=12,
        prop={
            "weight": "bold",
            "size": 12,
        },
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def make_optimization_plot(results: list[dict], path: Path) -> None:
    """BPE 학습 및 인코딩 최적화 성능을 별도 그래프로 저장한다."""

    # 이전 실험에서 측정한 학습 시간
    # 라이트 조건: 학습 텍스트 100,000자, vocab_size 1,000
    train_labels = [
        "기존 구현",
        "증분 Pair 업데이트",
        "Heap 적용\n(최종 통합)",
    ]

    train_times = [
        24.0766,  # 기존 구현
        3.0282,   # 증분 Pair 업데이트
        1.1209,   # 최신 통합 구현
    ]

    # 현재 JSON에서 가져오는 인코딩 측정값
    labels = [
        "스모크",
        "짧은 텍스트\n큰 어휘",
        "긴 텍스트\n작은 어휘",
        "라이트",
    ]

    encode_times = [
        r["encode_seconds"]
        for r in results
    ]

    optimized_times = [
        r["encode_optimized_seconds"]
        for r in results
    ]

    speedups = [
        r["encode_speedup"]
        for r in results
    ]

    # 한글 폰트는 set_korean_font()에서 설정한 값 사용
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(18, 7),
        gridspec_kw={"width_ratios": [0.9, 1.6]},
        layout="constrained",
    )

    fig.suptitle(
        "E1. BPE 최적화 성능 비교",
        fontsize=22,
        fontweight="bold",
    )

    # --------------------------------------------------
    # 1. BPE 학습 시간 비교
    # --------------------------------------------------

    ax = axes[0]

    x = list(range(len(train_labels)))

    bars = ax.bar(
        x,
        train_times,
        color=["#9AA5B1", "#3977A8", "#63A68A"],
        width=0.62,
    )

    ax.set_title(
        "BPE 학습 시간 비교\n(라이트 조건)",
        fontsize=15,
        fontweight="bold",
        pad=14,
    )

    ax.set_ylabel(
        "시간(초)",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        train_labels,
        fontsize=10,
        fontweight="bold",
    )

    ax.tick_params(axis="y", labelsize=10)

    ax.bar_label(
        bars,
        labels=[f"{v:.4f}s" for v in train_times],
        padding=5,
        fontsize=10,
        fontweight="bold",
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)
    ax.set_ylim(0, max(train_times) * 1.2)

    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")

    ax.text(
        0.5,
        0.91,
        "기존 대비 약 21.2배 단축",
        transform=ax.transAxes,
        ha="center",
        fontsize=11,
        fontweight="bold",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --------------------------------------------------
    # 2. 인코딩 시간 비교
    # --------------------------------------------------

    ax = axes[1]

    x = list(range(len(labels)))
    width = 0.34

    original_bars = ax.bar(
        [i - width / 2 for i in x],
        encode_times,
        width,
        label="기존 인코딩",
        color="#E39A45",
    )

    optimized_bars = ax.bar(
        [i + width / 2 for i in x],
        optimized_times,
        width,
        label="연결 리스트 최적화",
        color="#8B78B8",
    )

    ax.set_title(
        "인코딩 시간 비교\n(검증 리뷰 2,000개)",
        fontsize=15,
        fontweight="bold",
        pad=14,
    )

    ax.set_ylabel(
        "시간(초)",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        fontsize=10,
        fontweight="bold",
    )

    ax.tick_params(axis="y", labelsize=10)

    ax.legend(
        frameon=False,
        prop={
            "weight": "bold",
            "size": 10,
        },
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    ax.bar_label(
        original_bars,
        fmt="%.3f",
        padding=4,
        fontsize=9,
        fontweight="bold",
    )

    ax.bar_label(
        optimized_bars,
        fmt="%.3f",
        padding=4,
        fontsize=9,
        fontweight="bold",
    )

    ax.set_ylim(
        0,
        max(encode_times) * 1.25,
    )

    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")

    for i, ratio in enumerate(speedups):
        ax.text(
            i,
            max(encode_times[i], optimized_times[i]) * 1.12,
            f"{ratio:.1f}배",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --------------------------------------------------
    # 3. 정확성 검증
    # --------------------------------------------------

    all_encode_match = all(
        r["encode_matches"]
        for r in results
    )

    all_decode_match = all(
        r["decode_matches"]
        for r in results
    )

    if all_encode_match and all_decode_match:
        validation_text = (
            "정확성 검증 통과: "
            "4개 조건 모두 인코딩 결과 일치 및 원문 복원 성공"
        )
    else:
        validation_text = (
            f"정확성 검증 확인 필요 | "
            f"인코딩 일치: {all_encode_match} | "
            f"디코딩 복원: {all_decode_match}"
        )

    fig.text(
        0.5,
        -0.02,
        validation_text,
        ha="center",
        fontsize=11,
        fontweight="bold",
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

# --------------------------------------------------
# 실행
# --------------------------------------------------

def main() -> None:

    train_path = _DATA / "nsmc_lm_train.txt"
    val_path = _DATA / "nsmc_lm_val.txt"

    if not train_path.exists() or not val_path.exists():
        raise SystemExit(
            f"데이터가 없습니다: {train_path} / {val_path}\n"
            "먼저 python download_data.py를 실행하세요."
        )

    corpus, reviews = load_corpora(
        train_path,
        val_path,
    )

    print(
        f"학습 텍스트: {len(corpus)}자 / "
        f"검증 리뷰: {len(reviews)}개"
    )

    results = []

    for name, text_chars, vocab_size in CONDITIONS:

        text = corpus[:text_chars]

        if len(text) < text_chars:
            raise ValueError(
                f"{name}: 학습 텍스트 부족 "
                f"({len(text)} / {text_chars}자)"
            )

        result = measure(
            name,
            vocab_size,
            text,
            reviews,
        )

        results.append(result)

        print(
        f"  {name:<20} "
        f"어휘={result['vocab_size']:>4}  "
        f"실제어휘={result['vocab_found']:>4}  "
        f"병합={result['merges']:>4}  "
        f"평균토큰={result['avg_tokens_per_review']:>7.3f}  "
        f"문자당토큰={result['tokens_per_char']:>8.5f}  "
        f"학습={result['train_seconds']:>7.4f}s  "
        f"기존인코딩={result['encode_seconds']:>7.4f}s  "
        f"최적화인코딩={result['encode_optimized_seconds']:>7.4f}s  "
        f"속도개선={result['encode_speedup']:>5.2f}배  "
        f"인코딩일치={result['encode_matches']}  "
        f"디코딩={result['decode_seconds']:>7.4f}s  "
        f"복원={result['decode_matches']}  "
        f"32칸={result['fits_in_context_32']:>4}/{len(reviews)}  "
        f"64칸={result['fits_in_context_64']:>4}/{len(reviews)}"
    )

    results_path = (
        _HERE / "experiments_report/e1_tokenizer_results.json"
    )

    png_path = (
        _HERE / "experiments_report/e1_tokenizer.png"
    )
    optimization_png_path = (
        _HERE / "experiments_report/e1_optimization_comparison.png"
    )
    save_results(results, results_path)

    # 기존 토큰화 효율 그래프
    make_plot(results, png_path)

    # 신규 최적화 성능 비교 그래프
    make_optimization_plot(
        results,
        optimization_png_path,
    )

    print(f"\n결과 JSON 저장: {results_path}")
    print(f"기존 그래프 저장: {png_path}")
    print(f"최적화 그래프 저장: {optimization_png_path}")

if __name__ == "__main__":
    main()
