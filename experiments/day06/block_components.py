"""FeedForward의 GELU와 TransformerBlock의 잔차 연결을 비교한다."""

from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from experiments._plotting import prepare_plotting
from src.model import FeedForward, TransformerBlock


def plot_feedforward(feedforward, without_gelu):
    plt, korean = prepare_plotting()
    fig, ax = plt.subplots(figsize=(7.5, 4.7), layout="constrained")
    values = torch.linspace(-3, 3, 121)
    inputs = torch.stack((values, torch.zeros_like(values)), dim=-1)
    ax.plot(values, without_gelu(inputs)[:, 0], color="#5F6875", linestyle="--",
            label="GELU 생략" if korean else "Without GELU")
    ax.plot(values, feedforward(inputs)[:, 0], color="#176B87", linewidth=2.5,
            label="GELU 사용" if korean else "With GELU")
    points = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])
    outputs = feedforward(points)[:, 0]
    ax.scatter(points[:, 0], outputs, color="#176B87", zorder=3)
    for point, output in zip(points[:, 0], outputs):
        ax.annotate(f"{output:.4f}", (point.item(), output.item()), xytext=(-7, 10),
                    ha="right", textcoords="offset points")
    ax.axhline(0, color="#B3BDC5", linewidth=1, zorder=0)
    ax.set(
        title="같은 가중치에서 GELU가 바꾸는 출력" if korean else "GELU with fixed linear weights",
        xlabel="첫 번째 입력 성분" if korean else "First input component",
        ylabel="첫 번째 출력 성분" if korean else "First output component",
    )
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:g}")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(Path(__file__).with_name("feedforward_gelu.png"), dpi=160)
    plt.close(fig)


def plot_residual(depths, residual_norms, no_residual_norms):
    plt, korean = prepare_plotting()
    fig, ax = plt.subplots(figsize=(7.5, 4.7), layout="constrained")
    ax.plot(depths, residual_norms, "o-", color="#176B87", linewidth=2.5,
            label="잔차 연결 사용" if korean else "With residuals")
    ax.plot(depths, no_residual_norms, "s--", color="#A74323", linewidth=2.2,
            label="잔차 연결 생략" if korean else "Without residuals")
    for norms in (residual_norms, no_residual_norms):
        for depth, norm in zip(depths, norms):
            ax.annotate(f"{norm:.2f}", (depth, norm), xytext=(0, 7), ha="center",
                        textcoords="offset points")
    ax.set(
        xticks=depths, xlim=(0.5, 8.5), ylim=(0, 7.0),
        title="블록 깊이별 입력 기울기" if korean else "Input gradient across block depths",
        xlabel="블록 수" if korean else "Number of blocks",
        ylabel="입력 기울기의 L2 크기" if korean else "Input gradient L2 norm",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    fig.savefig(Path(__file__).with_name("residual_gradient.png"), dpi=160)
    plt.close(fig)


@torch.inference_mode()
def compare_feedforward():
    feedforward = FeedForward({"emb_dim": 2}).eval()
    expand, _, reduce = feedforward.layers
    expand.weight.zero_()
    expand.weight[:2].copy_(torch.eye(2))
    expand.bias.zero_()
    reduce.weight.zero_()
    reduce.weight[:, :2].copy_(torch.eye(2))
    reduce.bias.zero_()

    without_gelu = deepcopy(feedforward)
    without_gelu.layers[1] = nn.Identity()

    print("## FeedForward")
    print("| 첫 토큰 입력 | GELU 사용 | GELU 생략 | 두 번째 토큰 출력의 최대 변화 |")
    print("|---|---|---|---:|")
    baseline = torch.tensor([[[2.0, -2.0], [1.0, -1.0]]])
    changed = torch.tensor([[[-2.0, 2.0], [1.0, -1.0]]])
    baseline_output = feedforward(baseline)
    for inputs in (baseline, changed):
        transformed = feedforward(inputs)
        linear = without_gelu(inputs)
        second_token_delta = (transformed[0, 1] - baseline_output[0, 1]).abs().max().item()
        input_row, output_row, linear_row = [
            ", ".join(f"{value:.4f}" for value in tensor[0, 0])
            for tensor in (inputs, transformed, linear)
        ]
        print(f"| [{input_row}] | [{output_row}] | [{linear_row}] | {second_token_delta:.4f} |")

    plot_feedforward(feedforward, without_gelu)


def input_gradient_norm(blocks, inputs, probe, use_residual):
    x = inputs.detach().clone().requires_grad_(True)
    output = x
    for block in blocks:
        if use_residual:
            output = block(output)
        else:
            attention_output = block.drop_shortcut(block.att(block.norm1(output)))
            output = block.drop_shortcut(block.ff(block.norm2(attention_output)))
    score = (output[:, -1] * probe).sum()
    gradient, = torch.autograd.grad(score, x)
    return gradient.norm().item()


def compare_residual():
    torch.manual_seed(6)
    cfg = {"emb_dim": 16, "context_length": 4, "n_heads": 4,
           "drop_rate": 0.0, "qkv_bias": False}
    blocks = [TransformerBlock(cfg).eval() for _ in range(8)]
    inputs = torch.randn(1, cfg["context_length"], cfg["emb_dim"])
    probe = torch.randn(cfg["emb_dim"])

    print("\n## TransformerBlock")
    print("| 블록 수 | 잔차 연결 사용 시 입력 기울기 L2 | 잔차 연결 생략 시 입력 기울기 L2 |")
    print("|---:|---:|---:|")
    depths = (1, 4, 8)
    residual_norms = []
    no_residual_norms = []
    for depth in depths:
        with_residual = input_gradient_norm(blocks[:depth], inputs, probe, use_residual=True)
        without_residual = input_gradient_norm(blocks[:depth], inputs, probe, use_residual=False)
        residual_norms.append(with_residual)
        no_residual_norms.append(without_residual)
        print(f"| {depth} | {with_residual:.6f} | {without_residual:.6f} |")
    plot_residual(depths, residual_norms, no_residual_norms)


if __name__ == "__main__":
    compare_feedforward()
    compare_residual()
