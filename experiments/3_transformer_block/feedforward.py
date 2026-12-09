# 피드 포워드 신경망이 없으면 무엇이 달라지는가
# 비교 3가지 (Light 설정, 800 step, seed 2개):
#   피드 포워드 있음, 블록 2개 (과제 구조)
#   피드 포워드 없음, 블록 2개 (파라미터가 적다)
#   피드 포워드 없음, 블록 6개 (파라미터 수를 피드 포워드 있음 블록 2개와 거의 같게 맞춤)
import torch
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from small_gpt_variants import *
plt = setup_plot()

STEPS, SEEDS = 800, [123, 456]
train_loader, val_loader = get_loaders()
CASES = [("피드 포워드 있음, 블록 2개", 2, True, "tab:blue"),
         ("피드 포워드 없음, 블록 2개", 2, False, "tab:red"),
         ("피드 포워드 없음, 블록 6개", 6, False, "tab:purple")]


def n_used(m):
    # 피드 포워드가 없을 때 norm2는 쓰이지 않으므로 세지 않는다
    return sum(p.numel() for n, p in m.named_parameters() if not (n.endswith(("norm2.scale", "norm2.shift")) and not m.blocks[0].use_ff))


res = {}
for name, L, ff, _ in CASES:
    res[name] = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = ExpGPT(CFG, L, use_ff=ff)
        h = train(m, train_loader, val_loader, STEPS)
        res[name].append(h)
        print(f"[{name} seed {seed}] 파라미터 {n_used(m):,} | train(마지막 20 step 평균) {sum(h['train'][-20:]) / 20:.3f} | "
              f"val {h['val'][0]:.3f} → {h['val'][-1]:.3f}", flush=True)

fig, ax = plt.subplots(figsize=(8, 5))
for name, _, _, color in CASES:
    for k, h in enumerate(res[name]):
        ax.plot(h["val_step"], h["val"], "o" + ("-" if k == 0 else ":"), color=color, label=f"{name} seed {SEEDS[k]}")
ax.set_title("피드 포워드 있음 vs 없음, val loss")
ax.set_xlabel("step"); ax.set_ylabel("val loss"); ax.legend(fontsize=8)
save(fig, "feedforward_loss.png")
