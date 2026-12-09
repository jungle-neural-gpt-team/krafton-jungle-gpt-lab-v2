# 블록 안 순서를 어텐션 → 피드 포워드에서 피드 포워드 → 어텐션으로 바꾸면 무엇이 달라지는가
# 교재가 주장하는 내용은 아니고, 궁금해서 해 본 실험. 블록 1개 / 2개, Light 설정, 800 step, seed 2개.
import torch
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from small_gpt_variants import *
plt = setup_plot()

STEPS, SEEDS = 800, [123, 456]
train_loader, val_loader = get_loaders()
NAME = {"af": "어텐션 → 피드 포워드", "fa": "피드 포워드 → 어텐션"}
COLORS = {"af": "tab:blue", "fa": "tab:orange"}
res = {}
for L in [1, 2]:
    for order in ["af", "fa"]:
        res[(L, order)] = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            h = train(ExpGPT(CFG, L, order=order), train_loader, val_loader, STEPS)
            res[(L, order)].append(h)
            print(f"[블록 {L} {NAME[order]} seed {seed}] val {h['val'][0]:.3f} → {h['val'][-1]:.3f}", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for j, L in enumerate([1, 2]):
    ax = axes[j]
    for order in ["af", "fa"]:
        for k, h in enumerate(res[(L, order)]):
            ax.plot(h["val_step"], h["val"], "o" + ("-" if k == 0 else ":"), color=COLORS[order], label=f"{NAME[order]} seed {SEEDS[k]}")
    ax.set_title(f"블록 {L}개, val loss"); ax.set_xlabel("step"); ax.set_ylabel("val loss"); ax.legend(fontsize=8)
save(fig, "block_order_loss.png")
