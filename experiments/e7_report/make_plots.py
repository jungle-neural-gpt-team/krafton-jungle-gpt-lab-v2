import json
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["AppleGothic", "Noto Sans CJK KR", "NanumGothic"]
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
DATA = HERE / "e7_block_runs.json"
OUT = HERE / "e7_block_summary.png"

store = json.loads(DATA.read_text(encoding="utf-8"))["runs"]
additional_path = HERE / "e7_block_d128_h4_seed0.json"
if additional_path.exists():
    store.update(json.loads(additional_path.read_text(encoding="utf-8"))["runs"])
# 문자열로 정렬하면 "12" < "2"가 되므로 숫자로 바꾼 뒤 정렬한다
layers = sorted({int(key.split("_L")[1].split("_s")[0]) for key in store})

best = []
final = []
ms = []
gap = []
val_curves = {}
grad_flow = json.loads((HERE / "e7_grad_flow.json").read_text(encoding="utf-8"))

for n_layers in layers:
    key = f"d128_h4_L{n_layers}_s0"
    run = store[key]
    best.append(run["best_val"])
    final.append(run["final_val"])
    ms.append(run["ms_per_step"])
    gap.append(run["final_train"] - run["final_val"])
    val_curves[n_layers] = run["val_log"]

tiny_steps = [0, 50, 100, 150, 200]
tiny_loss = [7.1033, 3.9209, 1.3652, 0.4028, 0.1743]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

ax = axes[0, 0]
for n_layers in layers:
    log = val_curves[n_layers]
    ax.plot([p["step"] for p in log], [p["val"] for p in log], marker="o", label=f"L{n_layers}")
ax.set_title("검증 손실 vs step")
ax.set_xlabel("step")
ax.set_ylabel("검증 손실")
ax.grid(alpha=0.3)
ax.legend()

ax = axes[0, 1]
ax.plot(layers, best, marker="o", label="best 검증 손실")
ax.plot(layers, final, marker="s", label="final 검증 손실")
ax.set_xticks(layers)
ax.set_xticklabels([f"L{i}" for i in layers])
ax.set_title("best/final 검증 손실")
ax.set_ylabel("검증 손실")
ax.grid(alpha=0.3)
ax.legend(loc="upper right")
ax.text(
    0.5, 0.97,
    "L16: best 4.8139@1200 → final 4.8999\n"
    "L12: best 4.8110@1200 → final 4.8798\n"
    "L4: best = final 4.8550@1500",
    transform=ax.transAxes, ha="center", va="top", fontsize=8,
    bbox=dict(boxstyle="round", fc="white", alpha=0.85, ec="none"),
)

ax = axes[1, 0]
for n_layers in layers:
    blocks = grad_flow.get(f"L{n_layers}")
    if not blocks:
        continue
    blocks = blocks["blocks"]
    xs = [int(k) for k in blocks]
    ys = [blocks[str(i)] for i in xs]
    ax.plot(xs, ys, marker="o", label=f"L{n_layers}")
ax.set_title("층별 블록 파라미터 grad norm")
ax.set_xlabel("블록 인덱스")
ax.set_ylabel("grad L2 norm")
ax.grid(alpha=0.3)
ax.legend()

ax = axes[1, 1]
ax.semilogy(tiny_steps, tiny_loss, marker="o", color="#2f6f4e")
ax.axhline(6.9078, linestyle="--", color="gray", label="ln(1000)")
ax.set_title("작은 배치 암기 점검 (같은 (2, 7) 배치, 200 step)")
ax.set_xlabel("step")
ax.set_ylabel("교차 엔트로피 (로그 스케일)")
ax.grid(alpha=0.3, which="both")
ax.legend()

fig.suptitle("Day 7 블록 수 실험: Light, d128/h4, 1500 step, 시드 0")
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(OUT)
