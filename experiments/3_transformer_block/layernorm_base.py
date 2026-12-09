# 층 정규화 기본 조건: Light 기본 학습률 0.0003에서 사전 / 사후 / 없음 비교
# 블록 2 / 8 / 16, 400 step, 기울기 자르기 없음, seed 123
# 측정: (a') 400 step 학습 후 블록별 출력 표준편차 (16블록)
#       (b')  첫 step 블록별 기울기 크기 (16블록)
#       (c')  블록 수별 train / val loss
# 큰 학습률(0.003, 0.01) 실험은 layernorm.py
import torch
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from small_gpt_variants import *
plt = setup_plot()

STEPS, DEPTHS, VARIANTS = 400, [2, 8, 16], ["pre", "post", "none"]
COLORS = {"pre": "tab:blue", "post": "tab:orange", "none": "tab:red"}
NAME = {"pre": "사전 층 정규화", "post": "사후 층 정규화", "none": "층 정규화 없음"}
train_loader, val_loader = get_loaders()
xb, _ = next(iter(val_loader))


@torch.no_grad()
def act_std(model):
    model.eval()
    _, hidden = model(xb, return_hidden=True)
    model.train()
    return [h.std().item() for h in hidden]


res = {}
for L in DEPTHS:
    for ln in VARIANTS:
        torch.manual_seed(123)
        m = ExpGPT(CFG, L, final_norm=(ln != "none"), ln=ln)
        h = train(m, train_loader, val_loader, STEPS)
        std1 = act_std(m)
        res[(ln, L)] = dict(std1=std1, grad0=h["grad"][0], hist=h)
        print(f"[{NAME[ln]} 블록 {L}] 학습 후 출력 std 블록1 {std1[0]:.2f} → 마지막 {std1[-1]:.2f} | "
              f"첫 step 기울기 블록1 {h['grad'][0][0]:.4f}, 마지막 {h['grad'][0][-1]:.4f} | "
              f"val loss {h['val'][0]:.3f} → {h['val'][-1]:.3f}", flush=True)

fig, ax = plt.subplots(figsize=(7, 4.5))
for ln in VARIANTS:
    ax.plot(range(1, 17), res[(ln, 16)]["std1"], "o-", color=COLORS[ln], label=NAME[ln])
ax.set_title("(b) 학습률 0.0003, 400 step 학습 후 블록마다 출력의 표준편차 (16블록)")
ax.set_xlabel("블록 (1 = 입력 쪽)"); ax.set_ylabel("출력 표준편차"); ax.set_yscale("log"); plain_log(ax); ax.legend()
save(fig, "layernorm_b_std_after.png")

fig, ax = plt.subplots(figsize=(7, 4.5))
for ln in VARIANTS:
    ax.plot(range(1, 17), res[(ln, 16)]["grad0"], "o-", color=COLORS[ln], label=NAME[ln])
ax.set_title("(d) 첫 step, 블록마다 기울기 크기 (16블록)")
ax.set_xlabel("블록 (1 = 입력 쪽)"); ax.set_ylabel("기울기 크기 (L2)"); ax.set_yscale("log"); plain_log(ax); ax.legend()
save(fig, "layernorm_d_grad_first.png")

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
for j, L in enumerate(DEPTHS):
    ax = axes[j]
    for ln in VARIANTS:
        h = res[(ln, L)]["hist"]
        ax.plot(h["step"], smooth(h["train"]), color=COLORS[ln], alpha=0.5, label=f"{NAME[ln]} train")
        ax.plot(h["val_step"], h["val"], "o--", color=COLORS[ln], label=f"{NAME[ln]} val")
    ax.set_title(f"(f) 학습률 0.0003, 블록 {L}개, loss"); ax.set_xlabel("step"); ax.set_ylabel("loss")
    ax.set_ylim(3.5, 7.5); ax.legend(fontsize=7)
save(fig, "layernorm_f_loss_depth.png")
