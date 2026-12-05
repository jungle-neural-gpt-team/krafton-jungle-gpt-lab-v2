# Day 6 실험 1 · 층 정규화(LN)가 왜 필요한가 + LN 위치(Pre-LN vs Post-LN)
# 비교: pre (과제 구조: x = x + drop(att(norm(x))))
#       post (원래 트랜스포머: x = norm(x + drop(att(x))))
#       none (LN 전부 제거, final_norm 포함)
# 블록 수 2 / 8 / 16, Light 설정, 400 step, lr 3e-4, grad clip 없음(폭주를 그대로 보려고)
# 측정: (a) 학습 전 블록별 출력 표준편차  (b) 학습 첫 step 블록별 grad 크기  (c) train/val loss
#       (d) 추가: 16블록에서 lr 10배(3e-3)일 때 pre vs post 학습이 버티는지
import math, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from day6_common import *

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

STEPS, DEPTHS, VARIANTS = 400, [2, 8, 16], ["pre", "post", "none"]
COLORS = {"pre": "tab:blue", "post": "tab:orange", "none": "tab:red"}
train_loader, val_loader = get_loaders()
xb, _ = next(iter(val_loader))


def make(ln, L, seed=123):
    torch.manual_seed(seed)
    return ExpGPT(CFG, L, final_norm=(ln != "none"), ln=ln)


@torch.no_grad()
def act_std(model):
    model.eval()
    _, hidden = model(xb, return_hidden=True)
    model.train()
    return [h.std().item() for h in hidden]


res = {}
for L in DEPTHS:
    for ln in VARIANTS:
        m = make(ln, L)
        std0 = act_std(m)
        h = train(m, train_loader, val_loader, STEPS)
        std1 = act_std(m)
        res[(ln, L)] = dict(std0=std0, std1=std1, grad0=h["grad"][0], hist=h)
        print(f"[{ln:4s} L={L:2d}] 출력 std 학습 전 블록1 {std0[0]:.2f} → 마지막 {std0[-1]:.2f} | "
              f"학습 후 마지막 {std1[-1]:.2f} | grad 첫 step 블록1 {h['grad'][0][0]:.4f}, 마지막 {h['grad'][0][-1]:.4f} | "
              f"val loss {h['val'][0]:.3f} → {h['val'][-1]:.3f}", flush=True)

# (d) 큰 학습률
big = {}
for ln in ["pre", "post"]:
    m = make(ln, 16)
    h = train(m, train_loader, val_loader, STEPS, lr=3e-3)
    big[ln] = h
    print(f"[lr 3e-3, {ln}, L=16] val loss {h['val'][0]:.3f} → 최저 {min(h['val']):.3f} → 마지막 {h['val'][-1]:.3f}", flush=True)

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
ax = axes[0, 0]
for ln in VARIANTS:
    s = res[(ln, 16)]["std0"]
    ax.plot(range(1, 17), s, "o-", color=COLORS[ln], label=ln)
ax.set_title("(a) 학습 전 블록별 출력 표준편차 (16블록)")
ax.set_xlabel("블록 (1 = 입력 쪽)"); ax.set_ylabel("출력 std"); ax.legend()

ax = axes[0, 1]
for ln in VARIANTS:
    s = res[(ln, 16)]["std1"]
    ax.plot(range(1, 17), s, "o-", color=COLORS[ln], label=ln)
ax.set_title(f"(a') {STEPS} step 학습 후 블록별 출력 표준편차 (16블록)")
ax.set_xlabel("블록"); ax.set_ylabel("출력 std"); ax.set_yscale("log"); plain_log(ax); ax.legend()

ax = axes[0, 2]
for ln in VARIANTS:
    g = res[(ln, 16)]["grad0"]
    ax.plot(range(1, 17), g, "o-", color=COLORS[ln], label=ln)
ax.set_title("(b) 첫 step 블록별 grad 크기 (16블록)")
ax.set_xlabel("블록"); ax.set_ylabel("grad L2"); ax.set_yscale("log"); plain_log(ax); ax.legend()

for j, L in enumerate(DEPTHS):
    ax = axes[1, j]
    for ln in VARIANTS:
        h = res[(ln, L)]["hist"]
        ax.plot(h["step"], smooth(h["train"]), color=COLORS[ln], alpha=0.5, label=f"{ln} train")
        ax.plot(h["val_step"], h["val"], "o--", color=COLORS[ln], label=f"{ln} val")
    ax.set_title(f"(c) loss, 블록 {L}개")
    ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.set_ylim(3.5, 7.5); ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("day6_e1_layernorm.png", dpi=120)

fig, ax = plt.subplots(figsize=(7, 4.5))
for ln in ["pre", "post"]:
    h = big[ln]
    ax.plot(h["step"], smooth(h["train"]), color=COLORS[ln], alpha=0.5, label=f"{ln} train")
    ax.plot(h["val_step"], h["val"], "o--", color=COLORS[ln], label=f"{ln} val")
ax.set_title("(d) 16블록, 학습률 10배(3e-3): Pre-LN vs Post-LN")
ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.legend()
fig.tight_layout()
fig.savefig("day6_e1_layernorm_lr.png", dpi=120)
print("saved")
