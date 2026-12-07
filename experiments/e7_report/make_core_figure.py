import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
grad_flow = json.loads((HERE / "e7_grad_flow.json").read_text(encoding="utf-8"))

fig = plt.figure(figsize=(14, 9))
fig.patch.set_facecolor("white")

# 위: 학습 파이프라인
ax_top = fig.add_axes([0.04, 0.55, 0.92, 0.35])
ax_top.axis("off")

boxes = [
    (0.02, "배치\n(B, T)"),
    (0.24, "순전파\n모든 위치 logits\n(B, T, V)"),
    (0.46, "CE 손실\n스칼라 L"),
    (0.68, "역전파\n∂L/∂params"),
    (0.90, "AdamW step\nm, v, update"),
]
for i, (x, text) in enumerate(boxes):
    box = FancyBboxPatch(
        (x, 0.35), 0.16, 0.42,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.2,
        edgecolor="#334155",
        facecolor="#e2e8f0",
        transform=ax_top.transAxes,
    )
    ax_top.add_patch(box)
    ax_top.text(
        x + 0.08, 0.56, text,
        ha="center", va="center", fontsize=11, linespacing=1.5,
    )
    if i < len(boxes) - 1:
        ax_top.add_patch(
            FancyArrowPatch(
                (x + 0.165, 0.56), (x + 0.225, 0.56),
                arrowstyle="-|>", mutation_scale=16, linewidth=1.4,
                color="#334155", transform=ax_top.transAxes,
            )
        )

ax_top.text(
    0.5, 0.16,
    "각 블록: x + attn(x), x + ff(x)  |  블록 수는 이 경로를 몇 번 반복하는가",
    transform=ax_top.transAxes, ha="center", va="center", fontsize=12,
)
ax_top.text(
    0.5, 0.04,
    "손실은 모든 위치 CE의 평균  |  역전파는 같은 스칼라의 미분을 거꾸로 계산",
    transform=ax_top.transAxes, ha="center", va="center", fontsize=10, color="#475569",
)

# 아래: 블록별 grad norm
ax = fig.add_axes([0.08, 0.06, 0.84, 0.34])
for n_layers in [1, 2, 4, 8, 12]:
    blocks = grad_flow[f"L{n_layers}"]["blocks"]
    xs = [int(k) for k in blocks]
    ys = [blocks[str(i)] for i in xs]
    ax.plot(xs, ys, marker="o", linewidth=1.8, label=f"L{n_layers}")

ax.set_xticks([1, 2, 4, 8, 12])
ax.set_xticklabels(["1", "2", "4", "8", "12"])
ax.set_title("블록이 깊어져도 블록별 grad norm은 어떻게 변하나", fontsize=13)
ax.set_xlabel("블록 인덱스")
ax.set_ylabel("블록 파라미터 grad L2 norm")
ax.grid(alpha=0.3)
ax.legend(ncol=5, fontsize=9, loc="upper right")

fig.suptitle("학습의 핵심: 손실 → gradient → 업데이트, 깊이는 블록 경로 길이", fontsize=16)
fig.savefig(HERE / "e7_core_pipeline.png", dpi=160, bbox_inches="tight")
print(HERE / "e7_core_pipeline.png")
