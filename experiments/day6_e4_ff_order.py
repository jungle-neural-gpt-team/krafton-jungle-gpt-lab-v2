# Day 6 실험 4 · FeedForward가 필요한가  +  실험 5 · 어텐션 → FF 순서가 필요한가
# 실험 4 비교: FF 있음 (과제 구조) vs FF 없음 (블록 = attention 경로만). 블록 2개.
# 실험 5 비교: 어텐션 → FF (과제 구조) vs FF → 어텐션. 블록 1개, 2개.
# Light 설정, 800 step (= Light 5 epoch), seed 2개. 측정: train/val loss, 파라미터 수
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from day6_common import *

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

STEPS, SEEDS = 800, [123, 456]
train_loader, val_loader = get_loaders()


def run(name, L, **kw):
    out = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = ExpGPT(CFG, L, **kw)
        n_par = sum(p.numel() for p in m.parameters())
        h = train(m, train_loader, val_loader, STEPS)
        out.append(h)
        print(f"[{name} seed {seed}] 파라미터 {n_par:,} | train(마지막 20 step 평균) {sum(h['train'][-20:]) / 20:.3f} | "
              f"val {h['val'][0]:.3f} → {h['val'][-1]:.3f} (최저 {min(h['val']):.3f})", flush=True)
    return out


e4 = {"FF 있음": run("FF 있음, 블록2", 2), "FF 없음": run("FF 없음, 블록2", 2, use_ff=False)}
e5 = {}
for L in [1, 2]:
    e5[("af", L)] = run(f"어텐션→FF, 블록{L}", L) if L == 1 else e4["FF 있음"]
    e5[("fa", L)] = run(f"FF→어텐션, 블록{L}", L, order="fa")


def plot(ax, hs, color, label):
    for k, h in enumerate(hs):
        ls = "-" if k == 0 else ":"
        ax.plot(h["val_step"], h["val"], "o" + ls, color=color, label=f"{label} seed {SEEDS[k]}")


fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
plot(axes[0], e4["FF 있음"], "tab:blue", "FF 있음")
plot(axes[0], e4["FF 없음"], "tab:red", "FF 없음")
axes[0].set_title("실험 4: FF 있음 vs 없음 (블록 2개) val loss")
for j, L in enumerate([1, 2]):
    plot(axes[j + 1], e5[("af", L)], "tab:blue", "어텐션→FF")
    plot(axes[j + 1], e5[("fa", L)], "tab:orange", "FF→어텐션")
    axes[j + 1].set_title(f"실험 5: 순서 비교 (블록 {L}개) val loss")
for ax in axes:
    ax.set_xlabel("step"); ax.set_ylabel("val loss"); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("day6_e4_ff_order.png", dpi=120)
print("saved")
