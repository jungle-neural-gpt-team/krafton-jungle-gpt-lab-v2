"""Compare sliding windows while holding the input and window length fixed."""

from collections import Counter
from pathlib import Path

import torch

from experiments._plotting import prepare_plotting
from src.bpe import BPETokenizer
from src.configs import SMOKE_CONFIG, SMOKE_DATA
from src.dataset import GPTDatasetV1, create_dataloader_v1


class IdTokenizer:
    def encode(self, ids):
        return list(ids)


def show_small_example():
    ids = list(range(13))
    print("작은 예제 · 토큰 ID 0~12, 샘플 길이 4")
    for stride in (1, 2, 4):
        dataset = GPTDatasetV1(ids, IdTokenizer(), max_length=4, stride=stride)
        starts = []
        prefixes = []
        for x, y in dataset:
            inputs = x.tolist()
            starts.append(inputs[0])
            for position, target in enumerate(y.tolist()):
                if target == 5:
                    prefixes.append(inputs[:position + 1])
        print(f"stride {stride} | 샘플 {len(dataset)}개 | 시작점 {starts} | 정답 5의 앞 문맥 {prefixes}")


def measure_reviews(root):
    source = (root / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")
    reviews = [line for line in source.splitlines() if line.strip()][:20]
    if len(reviews) != 20:
        raise ValueError("Expected 20 validation reviews. Run download_data.py first.")
    text = "\n".join(reviews)
    tokenizer = BPETokenizer().load(root / SMOKE_DATA["vocab_path"])
    token_ids = tokenizer.encode(text)
    max_length = SMOKE_CONFIG["context_length"]
    rows = []

    print(f"NSMC 검증 리뷰 {len(reviews)}편 · 토큰 {len(token_ids)}개 · 샘플 길이 {max_length}")
    for stride in (max_length // 4, max_length // 2, max_length):
        loader = create_dataloader_v1(
            text, tokenizer, batch_size=4, max_length=max_length, stride=stride,
            shuffle=False, drop_last=False,
        )
        target_positions = Counter()
        for sample_index, (x, y) in enumerate(loader.dataset):
            start = sample_index * stride
            end = start + max_length
            if x.tolist() != token_ids[start:end] or y.tolist() != token_ids[start + 1:end + 1]:
                raise ValueError(f"Unexpected window at {start}, stride {stride}")
            # Repeated token IDs can occur at different positions in the original text.
            target_positions.update(range(start + 1, end + 1))

        total_targets = target_positions.total()
        unique_targets = len(target_positions)
        rows.append((stride, len(loader.dataset), len(loader), total_targets, unique_targets))
        print(
            f"stride {stride} | 샘플 {len(loader.dataset)}개 | 배치 {len(loader)}개 | "
            f"정답 칸 {total_targets:,}개 | 고유 원본 위치 {unique_targets:,}개 | "
            f"중복 정답 칸 {total_targets - unique_targets:,}개"
        )
    return rows


def plot_target_positions(rows, path):
    plt, korean = prepare_plotting()
    strides, _, _, totals, unique = zip(*rows)
    repeated = [total - count for total, count in zip(totals, unique)]
    labels = [f"stride {stride}" for stride in strides]
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    original = ax.bar(labels, unique, color="#2878a8",
                      label="고유 원본 정답 위치" if korean else "Unique source positions")
    duplicates = ax.bar(labels, repeated, bottom=unique, color="#e99645",
                        label="겹치며 추가된 정답 칸" if korean else "Repeated target slots")
    ax.bar_label(original, labels=[f"{count:,}" for count in unique], label_type="center", color="white")
    ax.bar_label(duplicates, labels=[f"+{count:,}" if count else "" for count in repeated],
                 label_type="center")
    ax.set(
        title="같은 리뷰에서 stride를 바꾸면 무엇이 늘어날까?" if korean else "What changes with stride?",
        ylabel="정답 칸 수" if korean else "Number of target slots",
    )
    ax.legend()
    ax.margins(y=0.1)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def show_embedding_sizes():
    samples = GPTDatasetV1(list(range(13)), IdTokenizer(), max_length=4, stride=2)
    ids = torch.stack([samples[index][0] for index in (0, 1)])
    positions = torch.arange(ids.shape[1])
    vocab = SMOKE_CONFIG["vocab_size"]
    context = SMOKE_CONFIG["context_length"]
    print(f"임베딩 비교 · 입력 {tuple(ids.shape)} · 어휘 {vocab}개 · 위치 {context}개")
    for dimension in (2, 4):
        token_embedding = torch.nn.Embedding(vocab, dimension)
        position_embedding = torch.nn.Embedding(context, dimension)
        output = token_embedding(ids) + position_embedding(positions)
        assert output.shape == (*ids.shape, dimension)
        parameters = token_embedding.weight.numel() + position_embedding.weight.numel()
        print(f"차원 {dimension} | 출력 {tuple(output.shape)} | 두 임베딩 표의 파라미터 {parameters:,}개")


def main():
    folder = Path(__file__).resolve().parent
    show_small_example()
    rows = measure_reviews(folder.parents[1])
    plot_target_positions(rows, folder / "day3_stride.png")
    show_embedding_sizes()


if __name__ == "__main__":
    main()
