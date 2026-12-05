# Day 6 실험 2 · 숏컷(residual)이 왜 필요한가
# 비교: 숏컷 있음 (과제 구조) vs 숏컷 없음 (x = drop(att(norm(x))), 더하기 제거). LN은 둘 다 Pre-LN.
# 블록 수 2 / 8 / 16, Light 설정, 400 step, lr 3e-4, grad clip 없음
# 측정: (a) 첫 step 블록별 grad 크기 (교재 그림 4-12와 같은 관점)  (b) 학습 중 블록 1 grad 크기  (c) loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from day6_common import *

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

STEPS, DEPTHS = 400, [2, 8, 16]
COLORS = {True: "tab:blue", False: "tab:red"}
NAME = {True: "숏컷 있음", False: "숏컷 없음"}
train_loader, val_loader = get_loaders()

res = {}
for L in DEPTHS:
    for sc in [True, False]:
        torch.manual_seed(123)
        m = ExpGPT(CFG, L, shortcut=sc)
        h = train(m, train_loader, val_loader, STEPS)
        res[(sc, L)] = h
        g0 = h["grad"][0]
        print(f"[{NAME[sc]} L={L:2d}] 첫 step grad 블록1 {g0[0]:.5f} / 마지막 블록 {g0[-1]:.5f} "
              f"(비율 {g0[0] / g0[-1]:.4f}) | val loss {h['val'][0]:.3f} → {h['val'][-1]:.3f}", flush=True)
        print("    첫 step 블록별 grad:", " ".join(f"{g:.4f}" for g in g0), flush=True)

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for j, L in enumerate(DEPTHS):
    ax = axes[0, j]
    for sc in [True, False]:
        ax.plot(range(1, L + 1), res[(sc, L)]["grad"][0], "o-", color=COLORS[sc], label=NAME[sc])
    ax.set_title(f"(a) 첫 step 블록별 grad 크기, 블록 {L}개"); ax.set_xticks(range(1, L + 1))
    ax.set_xlabel("블록 (1 = 입력 쪽)"); ax.set_ylabel("grad L2"); ax.set_yscale("log"); plain_log(ax); ax.legend()
    ax = axes[1, j]
    for sc in [True, False]:
        h = res[(sc, L)]
        ax.plot(h["step"], smooth(h["train"]), color=COLORS[sc], alpha=0.5, label=f"{NAME[sc]} train")
        ax.plot(h["val_step"], h["val"], "o--", color=COLORS[sc], label=f"{NAME[sc]} val")
    ax.set_title(f"(c) loss, 블록 {L}개")
    ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.set_ylim(3.5, 7.5); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("day6_e2_shortcut.png", dpi=120)

fig, ax = plt.subplots(figsize=(7, 4.5))
for sc in [True, False]:
    h = res[(sc, 16)]
    ax.plot(h["step"], smooth([g[0] for g in h["grad"]]), color=COLORS[sc], label=NAME[sc])
ax.set_title("(b) 16블록: 학습 중 블록 1(입력 쪽) grad 크기")
ax.set_xlabel("step"); ax.set_ylabel("grad L2"); ax.set_yscale("log"); plain_log(ax); ax.legend()
fig.tight_layout()
fig.savefig("day6_e2_shortcut_block1.png", dpi=120)
print("saved")
