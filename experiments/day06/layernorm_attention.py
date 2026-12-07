"""토큰 벡터의 중심과 크기 변화가 어텐션 가중치에 미치는 영향을 비교한다."""

from pathlib import Path

import torch

from experiments._plotting import prepare_plotting

from src.attention import MultiHeadAttention
from src.model import LayerNorm


def plot_changes(labels, changes):
    plt, korean = prepare_plotting()
    if not korean:
        labels = ["None", "Center only", "Scale only", "LayerNorm"]
    fig, ax = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
    offsets = (-0.19, 0.19)
    colors = ("#176B87", "#A74323")
    conditions = ("각 성분에 +3", "각 성분을 4배") if korean else ("Add 3", "Multiply by 4")
    for values, offset, color, condition in zip(zip(*changes), offsets, colors, conditions):
        positions = [index + offset for index in range(len(labels))]
        bars = ax.bar(positions, values, width=0.33, color=color, label=condition)
        annotations = [f"{value:.4f}" if value < 0.01 else f"{value:.2f}" for value in values]
        ax.bar_label(bars, labels=annotations, padding=4, fontsize=9)
    ax.set(
        xticks=range(len(labels)), xticklabels=labels, ylim=(0, 57),
        title="토큰 벡터 변화에 따른 어텐션 가중치의 민감도" if korean
        else "Attention sensitivity to an input token",
        ylabel="최대 가중치 변화 (pp)" if korean else "Max. weight change (pp)",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=160)
    plt.close(fig)


@torch.inference_mode()
def main():
    inputs = torch.tensor([[[-0.5, 0.5, -0.3, 0.3], [0.4, -0.2, 0.1, -0.4]]],
                          dtype=torch.float64)
    shifted = inputs.clone()
    shifted[:, -1, :] += 3
    scaled = inputs.clone()
    scaled[:, -1, :] *= 4

    attention = MultiHeadAttention(4, 4, context_length=2, dropout=0, num_heads=2)
    attention = attention.double().eval()
    for projection in (attention.W_query, attention.W_key, attention.W_value):
        projection.weight.copy_(torch.eye(4, dtype=inputs.dtype))

    norm = LayerNorm(4).double().eval()

    def center(x):
        return x - x.mean(dim=-1, keepdim=True)

    def divide_by_std(x):
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(variance + norm.eps)

    def last_token_weights(preprocess, x):
        _, weights = attention(preprocess(x), return_attention_weights=True)
        return weights[0, :, -1, :]

    methods = (
        ("처리 없음", torch.nn.Identity()),
        ("평균만 빼기", center),
        ("표준편차로만 나누기", divide_by_std),
        ("LayerNorm", norm),
    )

    print("| 입력 처리 | 기준 입력의 이전 토큰 가중치 (헤드 1 / 2) "
          "| +3 이동의 최대 변화 (pp) | ×4 확대의 최대 변화 (pp) |")
    print("|---|---:|---:|---:|")
    changes = []
    for label, preprocess in methods:
        baseline = last_token_weights(preprocess, inputs)
        shift_delta = (last_token_weights(preprocess, shifted) - baseline).abs().max().item()
        scale_delta = (last_token_weights(preprocess, scaled) - baseline).abs().max().item()
        changes.append((shift_delta * 100, scale_delta * 100))
        head1, head2 = baseline[:, 0].tolist()
        print(f"| {label} | {head1:.4f} / {head2:.4f} "
              f"| {shift_delta * 100:.6f} | {scale_delta * 100:.6f} |")
    plot_changes([label for label, _ in methods], changes)


if __name__ == "__main__":
    main()
