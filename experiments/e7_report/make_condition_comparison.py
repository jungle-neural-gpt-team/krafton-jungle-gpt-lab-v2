import json
from pathlib import Path

import matplotlib.pyplot as plt


plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))["runs"]


d128 = load("e7_block_runs.json")
d256 = load("e7_block_d256_h16_runs.json")
followup = load("e7_block_followup.json")

layers128 = [1, 2, 4, 8, 12]
layers256 = [4, 8, 12]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

ax = axes[0]
for n_layers in layers128:
    log = d128[f"d128_h4_L{n_layers}_s0"]["val_log"]
    ax.plot([p["step"] for p in log], [p["val"] for p in log], marker="o", label=f"L{n_layers}")
ax.set_title("조건 A: d128/h4, 1500 step, seed 0")
ax.set_xlabel("step")
ax.set_ylabel("검증 손실")
ax.grid(alpha=0.3)
ax.legend()

ax = axes[1]
for n_layers in layers256:
    log = d256[f"d256_h16_L{n_layers}_s0"]["val_log"]
    ax.plot([p["step"] for p in log], [p["val"] for p in log], marker="s", label=f"L{n_layers}")
ax.set_title("조건 B: d256/h16, 300 step, seed 0")
ax.set_xlabel("step")
ax.set_ylabel("검증 손실")
ax.grid(alpha=0.3)
ax.legend()

fig.suptitle("블록 수 조건 비교: 학습량과 모델 크기가 다름")
fig.tight_layout()
out = HERE / "e7_block_conditions.png"
fig.savefig(out, dpi=180)
print(out)