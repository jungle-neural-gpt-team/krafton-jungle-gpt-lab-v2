"""헤드 수와 입력 길이에 따른 어텐션 가중치 텐서 크기를 비교한다."""

from pathlib import Path

import torch

from experiments._plotting import prepare_plotting
from src.attention import MultiHeadAttention


def plot_sizes(head_counts, sizes_by_length):
    plt, korean = prepare_plotting()
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    for length, sizes in sizes_by_length.items():
        label = f"토큰 {length}개" if korean else f"{length} tokens"
        ax.plot(head_counts, sizes, marker="o", label=label)
        ax.annotate(f"{sizes[-1]:.3f} KB", (head_counts[-1], sizes[-1]),
                    xytext=(-6, 6), textcoords="offset points", ha="right")
    ax.set(
        title="헤드 수와 입력 길이에 따른 가중치 텐서 크기" if korean
        else "Attention weight size by head count and input length",
        xlabel="헤드 수 (2배 간격)" if korean else "Attention heads (doubling intervals)",
        ylabel="가중치 텐서 크기 (KB, 로그 눈금)" if korean
        else "Attention weight size (KB, log scale)",
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(head_counts, [str(heads) for heads in head_counts])
    size_ticks = (0.25, 1, 4, 16, 64, 128)
    ax.set_yticks(size_ticks, [str(size) for size in size_ticks])
    ax.margins(y=0.08)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=150)
    plt.close(fig)


def main():
    dimension = 32
    head_counts = (1, 2, 4, 8)
    lengths = (8, 32, 64)
    inputs = torch.zeros(1, max(lengths), dimension, dtype=torch.float32)
    sizes_by_length = {length: [] for length in lengths}

    print("| 헤드 | 헤드 차원 | 입력 길이 | 출력 shape | 가중치 원소 | KB | 파라미터 |")
    print("|---:|---:|---:|---|---:|---:|---:|")
    with torch.inference_mode():
        for heads in head_counts:
            attention = MultiHeadAttention(
                dimension, dimension, max(lengths), dropout=0.0, num_heads=heads
            ).float().eval()
            parameters = sum(parameter.numel() for parameter in attention.parameters())
            for length in lengths:
                output, weights = attention(inputs[:, :length], return_attention_weights=True)
                assert output.shape == (1, length, dimension)
                assert weights.shape == (1, heads, length, length)
                size_bytes = weights.numel() * weights.element_size()
                size_kb = size_bytes / 1_000
                sizes_by_length[length].append(size_kb)
                print(f"| {heads} | {attention.head_dim} | {length} | `{tuple(output.shape)}` "
                      f"| {weights.numel():,} | {size_kb:.3f} | {parameters:,} |")

    plot_sizes(head_counts, sizes_by_length)


if __name__ == "__main__":
    main()
