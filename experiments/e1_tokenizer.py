"""Measure the Day 2 tokenizer portion of the E1 scale experiment."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.bpe import BPETokenizer
from src.configs import LIGHT_CONFIG, LIGHT_DATA, SMOKE_CONFIG, SMOKE_DATA


ROOT = Path(__file__).resolve().parents[1]
PRESETS = {
    "Smoke": (SMOKE_DATA, SMOKE_CONFIG["context_length"]),
    "Light": (LIGHT_DATA, LIGHT_CONFIG["context_length"]),
}
CONTEXTS = tuple(context for _, context in PRESETS.values())
CONDITION_LABELS = {
    "Smoke": "Smoke 기본",
    "Short text, large vocab": "짧은 텍스트 · 큰 어휘",
    "Long text, small vocab": "긴 텍스트 · 작은 어휘",
    "Light": "Light 기본",
}


def preview(reviews):
    tokenizers = {
        name: BPETokenizer().load(ROOT / data["vocab_path"])
        for name, (data, _) in PRESETS.items()
    }
    for review in reviews[:3]:
        print(repr(review))
        for name, tokenizer in tokenizers.items():
            ids = tokenizer.encode(review)
            if tokenizer.decode(ids) != review:
                raise ValueError(f"{name} did not reconstruct {review!r}")
            print(f"  {name}: {len(ids)}토큰")


def prepare_plotting():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_path = os.environ.get("E1_KOREAN_FONT")
    copied_font = Path("/tmp/gpt-lab-malgun.ttf")
    if not font_path and copied_font.is_file():
        font_path = str(copied_font)
    if font_path:
        font_manager.fontManager.addfont(font_path)
        family = font_manager.FontProperties(fname=font_path).get_name()
    else:
        korean_families = {"Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"}
        family = next((font.name for font in font_manager.fontManager.ttflist
                       if font.name in korean_families), None)
    if family:
        plt.rcParams["font.family"] = family
    return plt, bool(family)


def plot_results(lengths, results, path):
    plt, korean = prepare_plotting()
    fig, (distribution, averages) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    bins = range(0, max(max(lengths[name]) for name in PRESETS) + 11, 10)
    for name, color in zip(PRESETS, ("tab:orange", "tab:blue")):
        distribution.hist(lengths[name], bins=bins, alpha=0.45, color=color, label=name)
        context = PRESETS[name][1]
        context_label = f"{name} 입력창 ({context}칸)" if korean else f"{name} context ({context})"
        distribution.axvline(context, color=color, linestyle="--", label=context_label)
    distribution.set(
        xlabel="리뷰당 토큰 수" if korean else "Tokens per review",
        ylabel="리뷰 수" if korean else "Reviews",
        title="Smoke와 Light의 토큰 수 분포" if korean else "Smoke and Light",
    )
    distribution.legend()

    labels = [
        f'{row["train_chars"]:,}자\n어휘 {row["target_vocab"]}개' if korean
        else f'{row["train_chars"]:,} chars\nvocab {row["target_vocab"]}'
        for row in results.values()
    ]
    bars = averages.bar(labels, [row["mean_tokens"] for row in results.values()])
    averages.bar_label(bars, fmt="%.1f", padding=3)
    averages.set(
        ylabel="리뷰당 평균 토큰 수" if korean else "Mean tokens per review",
        title="학습 글자 수와 어휘 크기 비교" if korean else "Training text and vocabulary size",
    )
    averages.margins(y=0.15)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_context_coverage(summary_path, figure_path):
    plt, korean = prepare_plotting()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    review_count = summary["reviews"]
    counts = [
        summary["conditions"][name]["fits_context"][str(context)]
        for context in CONTEXTS
        for name in PRESETS
    ]
    labels = [
        f"{name} · {context}칸" if korean else f"{name} · {context} slots"
        for context in CONTEXTS
        for name in PRESETS
    ]
    rates = [100 * count / review_count for count in counts]

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    title = "입력창에 리뷰 전체가 몇 개 들어갈까?" if korean else "How many reviews fit in the input window?"
    fig.suptitle(title, x=0.02, ha="left", fontsize=17)
    subtitle = (
        f"같은 리뷰 {review_count:,}개 비교 · 토큰 하나가 한 칸"
        if korean else f"Same {review_count:,} reviews · one token takes one slot"
    )
    ax.set_title(subtitle, loc="left")
    bars = ax.barh([0, 1, 2.4, 3.4], rates, height=0.66,
                   color=["tab:orange", "tab:blue"] * len(CONTEXTS), tick_label=labels)
    bar_labels = [f"{rate:.2f}%  ({count:,}{'개' if korean else ''})" for rate, count in zip(rates, counts)]
    ax.bar_label(bars, labels=bar_labels, padding=6)
    ax.invert_yaxis()
    xlabel = "리뷰 전체가 들어가는 비율 (%)" if korean else "Reviews that fit in full (%)"
    ax.set(xlim=(0, 114), xticks=range(0, 101, 20), xlabel=xlabel)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Show three reviews using the supplied vocabularies.")
    args = parser.parse_args()

    val_text = (ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")
    reviews = [line for line in val_text.splitlines() if line.strip()][:2000]
    if len(reviews) != 2000:
        raise ValueError("Expected 2,000 nonblank validation reviews. Run download_data.py first.")
    if args.preview:
        preview(reviews)
        return

    train_text = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")
    smoke_chars, light_chars = SMOKE_DATA["chars"], LIGHT_DATA["chars"]
    smoke_vocab, light_vocab = SMOKE_DATA["vocab_size"], LIGHT_DATA["vocab_size"]
    settings = {
        "Smoke": (smoke_chars, smoke_vocab),
        "Short text, large vocab": (smoke_chars, light_vocab),
        "Long text, small vocab": (light_chars, smoke_vocab),
        "Light": (light_chars, light_vocab),
    }
    lengths = {}
    results = {}
    for name, (chars, vocab) in settings.items():
        corpus = train_text[:chars]
        if len(corpus) != chars:
            raise ValueError(f"{name} needs {chars:,} training characters.")
        tokenizer = BPETokenizer(vocab_size=vocab)
        start = perf_counter()
        tokenizer.train(corpus)
        train_seconds = perf_counter() - start

        row = {
            "train_chars": chars, "target_vocab": vocab, "actual_vocab": len(tokenizer),
            "merges": len(tokenizer.merges), "train_seconds": round(train_seconds, 3),
        }
        if name in PRESETS:
            reference = BPETokenizer().load(ROOT / PRESETS[name][0]["vocab_path"])
            row["reference_match"] = (
                tokenizer.merges == reference.merges and tokenizer.id_to_token == reference.id_to_token
            )
            if not row["reference_match"]:
                raise ValueError(f"{name} training did not reproduce the supplied vocabulary.")

        counts = []
        for review in reviews:
            ids = tokenizer.encode(review)
            if tokenizer.decode(ids) != review:
                raise ValueError(f"{name} did not reconstruct {review!r}")
            counts.append(len(ids))
        lengths[name] = counts
        row["mean_tokens"] = round(mean(counts), 3)
        row["max_tokens"] = max(counts)
        row["fits_context"] = {context: sum(count <= context for count in counts) for context in CONTEXTS}
        results[name] = row
        print(
            f'{CONDITION_LABELS[name]} | 학습 {chars:,}자 | 어휘 {len(tokenizer):,}개 | '
            f'병합 {row["merges"]}회 | 평균 {row["mean_tokens"]:.3f}토큰 | '
            f'BPE 학습 {row["train_seconds"]:.3f}초',
            flush=True,
        )
        coverage = ", ".join(f"{context}칸 {count:,}개" for context, count in row["fits_context"].items())
        print(f"  입력창에 통째로 들어간 리뷰: {coverage}")
        if name in PRESETS:
            print("  제공 어휘와 일치")

    smoke, light = lengths["Smoke"], lengths["Light"]
    paired = {
        "light_shorter": sum(b < a for a, b in zip(smoke, light)),
        "equal_length": sum(a == b for a, b in zip(smoke, light)),
        "light_longer": sum(b > a for a, b in zip(smoke, light)),
    }
    examples = [
        {"review_number": number, "smoke_tokens": a, "light_tokens": b}
        for number, (a, b) in enumerate(zip(smoke[:3], light[:3]), start=1)
    ]
    output = {"reviews": len(reviews), "conditions": results, "paired": paired, "examples": examples}
    folder = Path(__file__).resolve().parent
    summary_path = folder / "e1_tokenizer_results.json"
    summary_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot_results(lengths, results, folder / "e1_tokenizer.png")
    plot_context_coverage(summary_path, folder / "e1_context_coverage.png")
    print(f'리뷰별 비교: Light가 더 짧음 {paired["light_shorter"]:,}개, '
          f'같음 {paired["equal_length"]:,}개, 더 김 {paired["light_longer"]:,}개')


if __name__ == "__main__":
    main()
