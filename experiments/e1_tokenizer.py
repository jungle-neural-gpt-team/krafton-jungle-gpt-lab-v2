# -*- coding: utf-8 -*-
"""
E1 실험 — vocab_size가 토큰화 효율에 미치는 영향.

실험 목적
---------
동일한 NSMC 검증 리뷰 2,000개를 대상으로
어휘 크기와 학습 텍스트 길이가 토큰화 효율에 미치는 영향을 측정한다.

실험 조건
---------
1. 스모크: 학습 텍스트 5,000자 / vocab_size 300
2. 짧은 텍스트·큰 어휘: 학습 텍스트 5,000자 / vocab_size 1,000
3. 긴 텍스트·작은 어휘: 학습 텍스트 100,000자 / vocab_size 300
4. 라이트: 학습 텍스트 100,000자 / vocab_size 1,000

비교 설계
---------
- 5,000자 조건: 어휘 크기 300 vs 1,000
- 100,000자 조건: 어휘 크기 300 vs 1,000
- Smoke vs Light: 학습 텍스트와 어휘 크기가 모두 다른 종합 비교

측정 항목
---------
1. 실제 어휘 수와 병합 수
2. 리뷰당 평균 토큰 수
3. 문자당 토큰 수
4. 학습·인코딩·디코딩 시간
5. 기존 인코딩과 최적화 인코딩 결과 일치 여부
6. 디코딩 후 원문 복원 여부
7. Context 32/64 수용 리뷰 수와 수용률
8. 동일 리뷰별 토큰 수 비교

실행
----
프로젝트 루트에서:
    python -m experiments.e1_tokenizer

결과 파일
---------
experiments/experiments_report/e1_tokenizer_results.json
experiments/experiments_report/e1_data_info.json
experiments/experiments_report/e1_tokenizer.png
experiments/experiments_report/e1_optimization_comparison.png
experiments/experiments_report/e1_context_coverage.png

주의
----
- 학습은 src.bpe_fast.FastBPETokenizer(최적화 버전)로 한다. 병합 결과는 과제 버전과 같다
  (tests/test_bpe_fast.py에서 확인).
- 기존 인코딩 = src.bpe.BPETokenizer.encode(과제 버전), 최적화 인코딩 = FastBPETokenizer.encode.
- src/bpe.py의 TODO를 먼저 구현해야 한다.
- Context 수용률은 개별 리뷰가 Context 안에 통째로 들어가는 비율이다.
- Context 수용률은 실제 모델 학습 성능이나 문맥 이해 능력을 의미하지 않는다.
"""

import json
import time
from pathlib import Path
import statistics
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

from src.bpe import BPETokenizer
from src.bpe_fast import FastBPETokenizer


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
# 경로 및 실험 설정
# --------------------------------------------------

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_DATA = _ROOT / "data"
_REPORT_DIR = _HERE / "e1_report"

N_REVIEWS = 2000

CONTEXTS = (32, 64)

CONDITIONS = [
    ("스모크", 5_000, 300),
    ("짧은 텍스트·큰 어휘 크기", 5_000, 1000),
    ("긴 텍스트·작은 어휘 크기", 100_000, 300),
    ("라이트", 100_000, 1000),
]

# 기존 구현 최적화 과정에서 측정한 라이트 조건 학습 시간
# 현재 E1 실행에서 다시 측정한 값이 아니라 과거 벤치마크 값이다.
HISTORICAL_TRAIN_TIMES = {
    "기존 구현": 24.0766,
    "증분 Pair 업데이트": 3.0282,
    "Heap 적용(최종 통합)": 1.1209,
}

# --------------------------------------------------
# 데이터 로드 및 구성 정보
# --------------------------------------------------

def load_corpora(train_path: Path, val_path: Path):
    """학습 텍스트와 검증 리뷰를 읽는다."""

    corpus = train_path.read_text(encoding="utf-8")

    reviews = val_path.read_text(
        encoding="utf-8"
    ).splitlines()

    reviews = reviews[:N_REVIEWS]

    return corpus, reviews


def make_data_info(
    train_path: Path,
    val_path: Path,
    corpus: str,
    reviews: list[str],
) -> dict:
    """E1에서 사용한 데이터 출처와 분할 과정을 기록한다."""

    return {
        "dataset": "Naver Sentiment Movie Corpus (NSMC)",

        "original_sources": {
            "train": (
                "https://raw.githubusercontent.com/"
                "e9t/nsmc/master/ratings_train.txt"
            ),
            "test": (
                "https://raw.githubusercontent.com/"
                "e9t/nsmc/master/ratings_test.txt"
            ),
        },

        "preprocessing": {
            "encoding": "UTF-8",
            "text_cleaning": (
                "연속 공백을 하나의 공백으로 변경하고 "
                "양끝 공백 제거"
            ),
            "random_seed": 42,
            "sentiment_validation_ratio": 0.08,
            "lm_validation_ratio": 0.08,
            "lm_char_limit": 1_500_000,
        },

        "data_split": {
            "step_1": (
                "NSMC ratings_train.txt를 seed 42로 셔플한다."
            ),
            "step_2": (
                "셔플한 데이터의 8%를 감성 분류 validation으로 분리한다."
            ),
            "step_3": (
                "나머지 데이터를 감성 분류 train 데이터로 사용한다."
            ),
            "step_4": (
                "감성 분류 train 데이터에서 앞부분 최대 "
                "1,500,000자를 선택한다."
            ),
            "step_5": (
                "선택한 리뷰 중 8%를 언어 모델 validation으로 분리한다."
            ),
            "step_6": (
                "nsmc_lm_train.txt와 nsmc_lm_val.txt를 생성한다."
            ),
        },

        "e1_data": {
            "train_file": str(train_path),
            "validation_file": str(val_path),

            "train_text_chars": len(corpus),

            "validation_reviews_used": len(reviews),
            "validation_text_chars": sum(
                len(review) for review in reviews
            ),

            "train_text_selection": (
                "nsmc_lm_train.txt의 앞부분에서 "
                "5,000자 또는 100,000자를 선택"
            ),

            "validation_selection": (
                f"nsmc_lm_val.txt의 앞 {N_REVIEWS}개 리뷰"
            ),

            "conditions": [
                {
                    "name": name,
                    "train_text_chars": text_chars,
                    "vocab_size": vocab_size,
                }
                for name, text_chars, vocab_size in CONDITIONS
            ],
        },

        "important_notes": [
            (
                "E1의 validation은 원본 ratings_test.txt가 아니라 "
                "nsmc_lm_val.txt이다."
            ),
            (
                "E1의 네 조건은 동일한 검증 리뷰를 사용한다."
            ),
            (
                "어휘 크기 효과를 비교할 때는 학습 텍스트 길이가 "
                "같은 조건끼리 비교해야 한다."
            ),
            (
                "Smoke와 Light 비교는 학습 텍스트 길이와 어휘 크기가 "
                "모두 달라지므로 어휘 크기만의 효과를 나타내지 않는다."
            ),
        ],
    }


def save_json(data: dict | list, path: Path) -> None:
    """JSON 파일을 저장한다."""

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# --------------------------------------------------
# 토크나이저 학습
# --------------------------------------------------

def train_tokenizer(vocab_size: int, corpus: str):
    """토크나이저 학습 및 학습 시간 측정."""

    tokenizer = FastBPETokenizer(vocab_size=vocab_size)

    start = time.perf_counter()
    tokenizer.train(corpus)
    train_seconds = time.perf_counter() - start

    return tokenizer, train_seconds

def save_tokenizer(tokenizer: FastBPETokenizer) -> None:
    """E2·E3에서 사용할 토크나이저 저장."""

    tokenizer_path = _ROOT / "experiments" /"e1_report" / "tokenizer.json"

    tokenizer_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tokenizer.save(tokenizer_path)

    print(f"토크나이저 저장 완료: {tokenizer_path}")

# --------------------------------------------------
# 실험 측정
# --------------------------------------------------

def measure(
    condition_name: str,
    vocab_size: int,
    corpus: str,
    reviews: list[str],
    save: bool = False,
) -> dict:
    """한 실험 조건의 측정 항목을 수집한다."""

    tokenizer, train_seconds = train_tokenizer(
    vocab_size,
    corpus,
    )

    if save:
        save_tokenizer(tokenizer)

    # 기존 인코딩 시간 (과제 버전: src/bpe.py)
    encode_start = time.perf_counter()

    encoded_reviews = [
        BPETokenizer.encode(tokenizer, review)
        for review in reviews
    ]

    encode_seconds = time.perf_counter() - encode_start

    # 최적화 인코딩 시간 (src/bpe_fast.py)
    optimized_start = time.perf_counter()

    optimized_encoded_reviews = [
        tokenizer.encode(review)
        for review in reviews
    ]

    encode_optimized_seconds = (
        time.perf_counter() - optimized_start
    )

    # 두 인코딩 결과 비교
    encode_matches = (
        encoded_reviews == optimized_encoded_reviews
    )

    # 리뷰별 토큰 수
    token_counts = [
        len(ids)
        for ids in encoded_reviews
    ]

    # 디코딩 시간
    decode_start = time.perf_counter()

    decoded_reviews = [
        tokenizer.decode(ids)
        for ids in encoded_reviews
    ]

    decode_seconds = time.perf_counter() - decode_start

    # 원문 복원 여부
    decode_matches = decoded_reviews == reviews

    # 실제 어휘 수와 병합 수
    vocab_found = len(tokenizer.id_to_token)
    merges = len(tokenizer.merges)

    # 리뷰당 평균 토큰 수
    total_tokens = sum(token_counts)

    avg_tokens_per_review = (
        total_tokens / len(reviews)
        if reviews else 0
    )

    # 문자당 토큰 수
    total_chars = sum(len(review) for review in reviews)

    tokens_per_char = (
        total_tokens / total_chars
        if total_chars else 0
    )

    # Context 길이별 수용 리뷰 수와 수용률
    context_results = {}

    for context in CONTEXTS:
        fits = sum(
            token_count <= context
            for token_count in token_counts
        )

        rate = (
            fits / len(reviews) * 100
            if reviews else 0
        )

        context_results[context] = {
            "count": fits,
            "rate_percent": round(rate, 2),
        }

    # 인코딩 속도 개선 배율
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

        "total_tokens": total_tokens,

        "avg_tokens_per_review": round(
            avg_tokens_per_review, 4
        ),

        "tokens_per_char": round(
            tokens_per_char, 6
        ),

        "fits_in_context_32": context_results[32]["count"],
        "fits_in_context_64": context_results[64]["count"],

        "context_coverage": {
            "32": context_results[32],
            "64": context_results[64],
        },

        # 동일 리뷰별 비교를 위한 내부 데이터
        "_token_counts": token_counts,
    }


# --------------------------------------------------
# 동일 리뷰별 토큰 수 비교
# --------------------------------------------------

def compare_two_conditions(
    results: list[dict],
    left_index: int,
    right_index: int,
) -> dict:
    """
    동일한 검증 리뷰에 대한 두 조건의 토큰 수를 비교한다.

    right 조건의 토큰 수가 더 적으면 right_shorter로 계산한다.
    """

    left = results[left_index]
    right = results[right_index]

    left_counts = left["_token_counts"]
    right_counts = right["_token_counts"]

    if len(left_counts) != len(right_counts):
        raise ValueError(
            "두 조건의 검증 리뷰 개수가 서로 다릅니다."
        )

    if not left_counts:
        raise ValueError("비교할 리뷰가 없습니다.")

    if len(left_counts) != left["review_count"]:
        raise ValueError("왼쪽 조건의 리뷰 수가 일치하지 않습니다.")

    if len(right_counts) != right["review_count"]:
        raise ValueError("오른쪽 조건의 리뷰 수가 일치하지 않습니다.")

    differences = [
        left_count - right_count
        for left_count, right_count in zip(
            left_counts,
            right_counts,
        )
    ]

    right_shorter = sum(
        difference > 0
        for difference in differences
    )

    equal_length = sum(
        difference == 0
        for difference in differences
    )

    right_longer = sum(
        difference < 0
        for difference in differences
    )

    total = len(differences)

    avg_left = sum(left_counts) / total
    avg_right = sum(right_counts) / total

    avg_reduction = avg_left - avg_right

    reduction_percent = (
        avg_reduction / avg_left * 100
        if avg_left > 0 else 0
    )

    sorted_differences = sorted(differences)

    middle = total // 2

    if total % 2 == 0:
        median_difference = (
            sorted_differences[middle - 1]
            + sorted_differences[middle]
        ) / 2
    else:
        median_difference = sorted_differences[middle]

    return {
        "left_condition": left["name"],
        "right_condition": right["name"],

        "left_train_chars": left["text_chars"],
        "right_train_chars": right["text_chars"],

        "left_vocab_size": left["vocab_size"],
        "right_vocab_size": right["vocab_size"],

        "review_count": total,

        "right_shorter": right_shorter,
        "equal_length": equal_length,
        "right_longer": right_longer,

        "right_shorter_percent": round(
            right_shorter / total * 100, 2
        ),

        "equal_length_percent": round(
            equal_length / total * 100, 2
        ),

        "right_longer_percent": round(
            right_longer / total * 100, 2
        ),

        "left_avg_tokens": round(avg_left, 4),
        "right_avg_tokens": round(avg_right, 4),

        "avg_token_reduction": round(
            avg_reduction, 4
        ),

        "avg_token_reduction_percent": round(
            reduction_percent, 2
        ),

        "median_token_reduction": round(
            median_difference, 4
        ),

        "total_left_tokens": sum(left_counts),
        "total_right_tokens": sum(right_counts),

        "interpretation": (
            "right 조건의 토큰 수가 left 조건보다 적으면 "
            "right_shorter로 집계한다."
        ),
    }


def compare_review_tokens(results: list[dict]) -> dict:
    """
    학습 텍스트 길이를 통제한 어휘 크기 비교와
    Smoke-Light 종합 비교를 수행한다.
    """

    comparisons = {
        # 동일한 5,000자 학습 텍스트
        "same_5000_chars": compare_two_conditions(
            results,
            0,
            1,
        ),

        # 동일한 100,000자 학습 텍스트
        "same_100000_chars": compare_two_conditions(
            results,
            2,
            3,
        ),

        # 학습 텍스트와 어휘 크기가 모두 다른 종합 비교
        "smoke_vs_light": compare_two_conditions(
            results,
            0,
            3,
        ),
    }

    print("\n[동일 리뷰별 토큰 수 비교]")

    comparison_labels = {
        "same_5000_chars": "5,000자 조건: 어휘 300 vs 1,000",
        "same_100000_chars": "100,000자 조건: 어휘 300 vs 1,000",
        "smoke_vs_light": "Smoke vs Light 종합 비교",
    }

    for key, comparison in comparisons.items():
        print(f"\n{comparison_labels[key]}")

        print(
            f"오른쪽 조건의 토큰 수가 더 적음: "
            f"{comparison['right_shorter']:,}개 "
            f"({comparison['right_shorter_percent']:.2f}%)"
        )

        print(
            f"토큰 수 같음: "
            f"{comparison['equal_length']:,}개 "
            f"({comparison['equal_length_percent']:.2f}%)"
        )

        print(
            f"오른쪽 조건의 토큰 수가 더 많음: "
            f"{comparison['right_longer']:,}개 "
            f"({comparison['right_longer_percent']:.2f}%)"
        )

        print(
            f"평균 토큰 수 변화: "
            f"{comparison['left_avg_tokens']:.4f} → "
            f"{comparison['right_avg_tokens']:.4f}"
        )

        print(
            f"평균 토큰 감소율: "
            f"{comparison['avg_token_reduction_percent']:.2f}%"
        )

    return comparisons



# --------------------------------------------------
# 그래프 공통 설정
# --------------------------------------------------

COLORS = {
    300: "#3977A8",
    1000: "#E39A45",
    "original": "#3977A8",
    "optimized": "#E39A45",
    32: "#3977A8",
    64: "#E39A45",
}

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "axes.labelweight": "bold",
    "xtick.labelsize": 12,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def style_axis(ax):
    """그래프 공통 스타일."""

    ax.grid(
        axis="y",
        linestyle="--",
        linewidth=0.8,
        alpha=0.25,
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")

    ax.tick_params(
        axis="both",
        length=0,
        pad=8,
    )


def save_figure(fig, path: Path):
    """그래프 저장 및 메모리 정리."""

    path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        path,
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"그래프 저장 완료: {path}")


# --------------------------------------------------
# 그래프 1. 토큰화 효율 비교
# --------------------------------------------------

def make_plot(results, path):
    """실험 조건별 평균, 중앙값, 표준편차 비교."""

    labels = [
        "5천 자\n어휘 300",
        "5천 자\n어휘 1,000",
        "10만 자\n어휘 300",
        "10만 자\n어휘 1,000",
    ]

    means = [
        statistics.mean(r["_token_counts"])
        for r in results
    ]

    medians = [
        statistics.median(r["_token_counts"])
        for r in results
    ]

    std_devs = [
        statistics.pstdev(r["_token_counts"])
        for r in results
    ]

    x = list(range(len(results)))
    width = 0.32

    fig, ax = plt.subplots(figsize=(13, 7))

    # 평균 토큰 수: 표준편차를 오차 막대로 표시
    mean_bars = ax.bar(
        [i - width / 2 for i in x],
        means,
        width,
        label="평균 토큰 수",
        color="#3977A8",
        yerr=std_devs,
        capsize=6,
        error_kw={
            "elinewidth": 1.5,
            "capthick": 1.5,
            "ecolor": "#444444",
        },
    )

    # 중앙값
    median_bars = ax.bar(
        [i + width / 2 for i in x],
        medians,
        width,
        label="중앙값",
        color="#E39A45",
    )

    # 평균과 중앙값 수치 표시
    ax.bar_label(
        mean_bars,
        fmt="%.1f",
        padding=4,
        fontsize=10,
        fontweight="bold",
    )

    ax.bar_label(
        median_bars,
        fmt="%.1f",
        padding=4,
        fontsize=10,
        fontweight="bold",
    )

    # 표준편차 수치 표시
    max_value = max(
        (mean + std for mean, std in zip(means, std_devs)),
        default=1,
    )

    for i, (mean, std) in enumerate(zip(means, std_devs)):
        ax.text(
            i - width / 2,
            mean + std + max_value * 0.025,
            f"표준편차 {std:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#444444",
        )

    ax.set_title(
        "문맥 길이에 따른 리뷰 수용률",
        pad=22,
        fontsize=19,
        fontweight="bold",
    )

    ax.set_ylabel(
        "리뷰당 토큰 수",
        labelpad=12,
        fontweight="bold",
    )

    ax.set_xlabel(
        "학습 데이터 길이 및 어휘 크기",
        labelpad=12,
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        fontweight="bold",
    )

    ax.legend(
        loc="upper right",
        frameon=False,
    )

    ax.set_ylim(0, max_value * 1.25)

    style_axis(ax)

    fig.text(
        0.5,
        0.025,
        "동일한 NSMC 검증 리뷰 2,000개 기준 · 오차 막대는 표준편차",
        ha="center",
        fontsize=10,
        color="#555555",
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1])

    save_figure(fig, path)

# --------------------------------------------------
# 그래프 2. 인코딩 최적화 성능 비교
# --------------------------------------------------

def make_optimization_plot(
    results: list[dict],
    path: Path,
) -> None:
    """
    현재 E1 실행에서 측정한 기존 인코딩과
    최적화 인코딩의 실행 시간을 비교한다.
    """

    labels = [
        "스모크",
        "5,000자\n큰 어휘",
        "100,000자\n작은 어휘",
        "라이트",
    ]

    original_times = [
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

    x = list(range(len(results)))
    width = 0.32

    fig, ax = plt.subplots(figsize=(14, 7))

    original_bars = ax.bar(
        [i - width / 2 for i in x],
        original_times,
        width,
        label="기존 인코딩",
        color=COLORS["original"],
        edgecolor="white",
        linewidth=1,
    )

    optimized_bars = ax.bar(
        [i + width / 2 for i in x],
        optimized_times,
        width,
        label="최적화 인코딩",
        color=COLORS["optimized"],
        edgecolor="white",
        linewidth=1,
    )

    ax.set_title(
        "기존 인코딩과 최적화 인코딩 실행 시간",
        pad=22,
        fontsize=19,
        fontweight="bold",
    )

    ax.set_ylabel(
        "실행 시간(초)",
        labelpad=12,
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        fontweight="bold",
    )

    ax.legend(
        loc="upper right",
        frameon=False,
    )

    ax.bar_label(
        original_bars,
        labels=[
            f"{value:.4f}s"
            for value in original_times
        ],
        padding=5,
        fontsize=10,
        fontweight="bold",
    )

    ax.bar_label(
        optimized_bars,
        labels=[
            f"{value:.4f}s"
            for value in optimized_times
        ],
        padding=5,
        fontsize=10,
        fontweight="bold",
    )

    # 속도 개선 배율은 실제 측정값으로 계산
    for i, ratio in enumerate(speedups):
        max_value = max(
            original_times[i],
            optimized_times[i],
        )

        if ratio > 1:
            status = f"{ratio:.2f}배 빠름"
        elif ratio < 1:
            status = f"{1 / ratio:.2f}배 느림" if ratio > 0 else "측정 불가"
        else:
            status = "동일"

        ax.text(
            i,
            max_value * 1.22,
            status,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#333333",
        )

    max_time = max(
        original_times + optimized_times,
        default=1,
    )

    ax.set_ylim(0, max_time * 1.55)

    style_axis(ax)

    fig.text(
        0.5,
        0.025,
        "동일한 검증 리뷰 2,000개 인코딩 기준 · 현재 E1 실행 측정값",
        ha="center",
        fontsize=11,
        color="#555555",
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1])

    save_figure(fig, path)


# --------------------------------------------------
# 그래프 3. Context Coverage
# --------------------------------------------------

def make_context_coverage_plot(
    results: list[dict],
    path: Path,
) -> None:
    """
    Context 32와 64에서 개별 리뷰가 수용되는 비율을 비교한다.
    """

    labels = [
        "스모크",
        "5,000자\n큰 어휘",
        "100,000자\n작은 어휘",
        "라이트",
    ]

    rates_32 = [
        r["context_coverage"]["32"]["rate_percent"]
        for r in results
    ]

    rates_64 = [
        r["context_coverage"]["64"]["rate_percent"]
        for r in results
    ]

    x = list(range(len(results)))
    width = 0.32

    fig, ax = plt.subplots(figsize=(14, 7))

    bars_32 = ax.bar(
        [i - width / 2 for i in x],
        rates_32,
        width,
        label="Context 32",
        color=COLORS[32],
        edgecolor="white",
        linewidth=1,
    )

    bars_64 = ax.bar(
        [i + width / 2 for i in x],
        rates_64,
        width,
        label="Context 64",
        color=COLORS[64],
        edgecolor="white",
        linewidth=1,
    )

    ax.set_title(
        "Context 크기별 리뷰 수용률",
        pad=22,
        fontsize=19,
        fontweight="bold",
    )

    ax.set_ylabel(
        "수용률(%)",
        labelpad=12,
        fontweight="bold",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        fontweight="bold",
    )

    ax.set_ylim(0, 110)

    ax.set_yticks(range(0, 101, 20))

    ax.legend(
        loc="upper left",
        frameon=False,
    )

    ax.bar_label(
        bars_32,
        labels=[
            f"{value:.1f}%"
            for value in rates_32
        ],
        padding=5,
        fontsize=11,
        fontweight="bold",
    )

    ax.bar_label(
        bars_64,
        labels=[
            f"{value:.1f}%"
            for value in rates_64
        ],
        padding=5,
        fontsize=11,
        fontweight="bold",
    )

    style_axis(ax)

    fig.text(
        0.5,
        0.025,
        "동일한 NSMC 검증 리뷰 2,000개 기준 · 리뷰 전체가 Context 안에 들어가는 비율",
        ha="center",
        fontsize=11,
        color="#555555",
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1])

    save_figure(fig, path)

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

    if not reviews:
        raise ValueError("검증 리뷰가 없습니다.")

    print("\n[데이터 구성]")
    print(f"학습 데이터 파일: {train_path}")
    print(f"검증 데이터 파일: {val_path}")
    print(f"학습 텍스트: {len(corpus):,}자")
    print(f"검증 리뷰: {len(reviews):,}개")
    print(
        "검증 데이터 출처: NSMC ratings_train.txt에서 "
        "분리된 nsmc_lm_val.txt"
    )

    data_info = make_data_info(
        train_path,
        val_path,
        corpus,
        reviews,
    )

    results = []

    print("\n[실험 결과]")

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
            save=(name == "라이트"),
        )

        results.append(result)

        print(
            f"{name:<20} "
            f"목표어휘={result['vocab_size']:>4}  "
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
            f"Context32={result['fits_in_context_32']:>4}/"
            f"{len(reviews)}  "
            f"Context64={result['fits_in_context_64']:>4}/"
            f"{len(reviews)}"
        )

    # 동일 리뷰별 비교
    comparisons = compare_review_tokens(results)

    # 결과 파일 경로
    results_path = (
        _REPORT_DIR / "e1_tokenizer_results.json"
    )

    data_info_path = (
        _REPORT_DIR / "e1_data_info.json"
    )

    png_path = (
        _REPORT_DIR / "e1_tokenizer.png"
    )

    optimization_png_path = (
        _REPORT_DIR / "e1_optimization_comparison.png"
    )

    context_png_path = (
        _REPORT_DIR / "e1_context_coverage.png"
    )
    tokenizer_path = (
        _ROOT / "experiments" / "e2_report" / "tokenizer.json"
    )

    # 내부 비교용 토큰 수는 결과 JSON에서 제외
    public_results = []

    for result in results:
        public_results.append({
            key: value
            for key, value in result.items()
            if key != "_token_counts"
        })

    # 실험 결과 저장
    save_json(
        public_results,
        results_path,
    )

    # 데이터 출처 및 동일 리뷰 비교 결과 저장
    data_info["review_token_comparisons"] = comparisons

    data_info["context_coverage_definition"] = {
        "context_32": (
            "리뷰의 토큰 수가 32개 이하이면 수용된 것으로 계산한다."
        ),
        "context_64": (
            "리뷰의 토큰 수가 64개 이하이면 수용된 것으로 계산한다."
        ),
        "formula": (
            "수용률(%) = Context 크기 이하인 리뷰 수 "
            "/ 전체 검증 리뷰 수 × 100"
        ),
        "limitation": (
            "개별 리뷰가 Context 안에 통째로 들어가는 비율이다. "
            "여러 리뷰를 이어 붙이는 방식이나 긴 리뷰를 분할하는 "
            "방식은 측정하지 않는다. 실제 모델의 학습 성능이나 "
            "문맥 이해 능력을 직접 나타내는 지표도 아니다."
        ),
    }

    data_info["optimization_benchmark"] = {
        "description": (
            "최적화 그래프의 학습 시간은 현재 E1 실행에서 "
            "측정한 값이 아니라 과거 라이트 조건 벤치마크 값이다."
        ),
        "train_seconds": HISTORICAL_TRAIN_TIMES,
    }

    save_json(
        data_info,
        data_info_path,
    )

    # 그래프 생성
    make_plot(
        results,
        png_path,
    )

    make_optimization_plot(
        results,
        optimization_png_path,
    )

    make_context_coverage_plot(
        results,
        context_png_path,
    )

    print("\n[결과 파일]")
    print(f"결과 JSON: {results_path}")
    print(f"데이터 정보 JSON: {data_info_path}")
    print(f"토큰화 그래프: {png_path}")
    print(f"최적화 그래프: {optimization_png_path}")
    print(f"Context Coverage 그래프: {context_png_path}")

    print("\n[Context 수용률 해석]")
    print(
        "Context 수용률은 개별 리뷰의 토큰 수가 "
        "Context 크기 이하인 비율입니다."
    )
    print(
        "실제 모델 학습 성능이나 문맥 이해 능력을 "
        "직접 나타내는 지표는 아닙니다."
    )

if __name__ == "__main__":
    main()
