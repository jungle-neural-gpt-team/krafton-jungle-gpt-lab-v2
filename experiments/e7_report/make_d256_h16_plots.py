import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "e7_block_d256_h16_runs.json").read_text(encoding="utf-8"))["runs"]

fig, ax = plt.subplots(figsize=(8, 4.8))
for key, label in [
    ("d256_h16_L4_s0", "L4"),
    ("d256_h16_L8_s0", "L8"),
    ("d256_h16_L12_s0", "L12"),
]:
    run = data[key]
    steps = [p["step"] for p in run["val_log"]]
    vals = [p["val"] for p in run["val_log"]]
    ax.plot(steps, vals, marker="o", linewidth=2, label=label)
    best = min(zip(vals, steps))
    ax.scatter([best[1]], [best[0]], s=45, zorder=5)

ax.set_xlabel("training step")
ax.set_ylabel("validation loss")
ax.set_title("Light / d256 / h16 / 300 steps")
ax.grid(alpha=0.25)
ax.legend(title="layers")
fig.tight_layout()
out = HERE / "e7_block_d256_h16.png"
fig.savefig(out, dpi=180)
print(out)