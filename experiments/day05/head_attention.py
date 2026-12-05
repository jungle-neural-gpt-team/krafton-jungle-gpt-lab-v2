"""같은 토큰 자리에서 헤드별로 무엇을 참고하는지 확인한다."""

from pathlib import Path

import torch

from experiments._plotting import prepare_plotting
from src.attention import MultiHeadAttention


def plot_weights(weights, tokens):
    plt, korean = prepare_plotting()
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    positions = range(len(tokens))
    for head, (offset, color) in enumerate(((-0.18, "#2878a8"), (0.18, "#e99645"))):
        bars = ax.bar([position + offset for position in positions],
                      weights[head].tolist(), width=0.34, color=color,
                      label=f"헤드 {head + 1}" if korean else f"Head {head + 1}")
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(positions, tokens if korean else ("I", "an apple", "ate"))
    ax.set(
        title="같은 ‘먹었다’ 자리에서 각 헤드는 어디를 참고했나?" if korean
        else "Where does each head attend for 'ate'?",
        ylabel="어텐션 가중치" if korean else "Attention weight",
        ylim=(0, 0.74),
    )
    ax.legend()
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=150)
    plt.close(fig)


def main():
    tokens = ("나는", "사과를", "먹었다")
    inputs = torch.tensor([[[2.0, 0.0, 0.0, 1.0],
                            [0.0, 1.0, 2.0, 3.0],
                            [1.0, 0.0, 1.0, 0.0]]])
    attention = MultiHeadAttention(
        d_in=4, d_out=4, context_length=len(tokens), dropout=0.0, num_heads=2
    ).eval()

    # 입력과 결합 결과를 직접 대조할 수 있도록 선형 변환을 항등으로 둔다.
    with torch.no_grad():
        identity = torch.eye(4)
        for projection in (attention.W_query, attention.W_key, attention.W_value):
            projection.weight.copy_(identity)
        attention.out_proj.weight.copy_(identity)
        attention.out_proj.bias.zero_()
        output, weights = attention(inputs, return_attention_weights=True)

    last_token_weights = weights[0, :, -1]
    last_token_output = output[0, -1]
    head_outputs = last_token_output.split(attention.head_dim)

    print(f"기준 토큰: {tokens[-1]}")
    print(f"| 헤드 | {' | '.join(tokens)} | 문맥 벡터 |")
    print("|---|---:|---:|---:|---|")
    for head, (row, vector) in enumerate(zip(last_token_weights, head_outputs), 1):
        probabilities = " | ".join(f"{weight:.3f}" for weight in row)
        coordinates = ", ".join(f"{value:.3f}" for value in vector)
        print(f"| {head} | {probabilities} | `[{coordinates}]` |")
    print("이어 붙인 출력:", [round(value, 3) for value in last_token_output.tolist()])
    plot_weights(last_token_weights, tokens)


if __name__ == "__main__":
    main()
