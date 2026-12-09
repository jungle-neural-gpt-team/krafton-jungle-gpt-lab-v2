# 층 정규화(LN)가 없거나 위치가 바뀌면 블록을 깊게 쌓았을 때 무엇이 달라지는가 (큰 학습률 조건)
# 비교: pre (과제 구조: x = x + drop(att(norm(x))))
#       post (원래 트랜스포머: x = norm(x + drop(att(x))))
#       none (LN 전부 제거, final_norm 포함)
# 블록 16개, Light 설정, 400 step, 기울기 자르기 없음, seed 123
# 학습률 3가지: 0.0003(Light 기본) / 0.003(10배) / 0.01(약 33배). 학습률이 클수록 문제가 잘 드러난다.
# 측정: (a) 학습 전 블록별 출력 표준편차
#       (c) 학습 전 블록별 어텐션 가중치 최댓값 (숫자가 커지면 softmax가 한 토큰에 몰리는지)
#       (e) 학습률 0.01에서 학습하는 동안 블록 1의 기울기 크기 (매 step)
#       (g) 학습률별 val loss
# (b) 학습 후 표준편차, (d) 첫 step 블록별 기울기, (f) 블록 수별 loss 는 layernorm_base.py
import torch
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from small_gpt_variants import *
plt = setup_plot()

L, STEPS, LRS, VARIANTS = 16, 400, [3e-4, 3e-3, 1e-2], ["pre", "post", "none"]
COLORS = {"pre": "tab:blue", "post": "tab:orange", "none": "tab:red"}
NAME = {"pre": "사전 층 정규화", "post": "사후 층 정규화", "none": "층 정규화 없음"}
train_loader, val_loader = get_loaders()
xb, _ = next(iter(val_loader))


def make(ln):
    torch.manual_seed(123)
    return ExpGPT(CFG, L, final_norm=(ln != "none"), ln=ln)


@torch.no_grad()
def act_std(model):
    model.eval()
    _, hidden = model(xb, return_hidden=True)
    model.train()
    return [h.std().item() for h in hidden]


std0, res, peak0 = {}, {}, {}
for ln in VARIANTS:
    m = make(ln)
    std0[ln] = act_std(m)
    peak0[ln] = attn_peak(m, xb)
    print(f"[{NAME[ln]}] 학습 전 출력 std 블록1 {std0[ln][0]:.2f} → 블록16 {std0[ln][-1]:.2f} | "
          f"어텐션 최댓값 " + " ".join(f"{p:.3f}" for p in peak0[ln]), flush=True)
    for lr in LRS:
        m = make(ln)
        h = train(m, train_loader, val_loader, STEPS, lr=lr)
        res[(ln, lr)] = h
        g1 = [g[0] for g in h["grad"]]
        nan = sum(1 for v in h["train"] if v != v)
        print(f"[{NAME[ln]} lr {lr:g}] val loss {h['val'][0]:.3f} → {h['val'][-1]:.3f} (최저 {min(h['val']):.3f}) | "
              f"블록1 기울기 중앙값 {sorted(g1)[len(g1) // 2]:.3f}, 최대 {max(g1):.2f} | nan step {nan}", flush=True)
        if nan:
            first = next(i for i, v in enumerate(h["train"]) if v != v)
            big = next(i for i, g in enumerate(g1) if g > 100)
            print(f"    loss가 처음 nan이 된 step {first}, 블록1 기울기가 처음 100을 넘은 step {big}", flush=True)

# (a)
fig, ax = plt.subplots(figsize=(7, 4.5))
for ln in VARIANTS:
    ax.plot(range(1, L + 1), std0[ln], "o-", color=COLORS[ln], label=NAME[ln])
ax.set_title("(a) 학습 전, 블록마다 출력의 표준편차 (16블록)")
ax.set_xlabel("블록 (1 = 입력 쪽)"); ax.set_ylabel("출력 표준편차"); ax.legend()
save(fig, "layernorm_a_std.png")

# (b)
fig, ax = plt.subplots(figsize=(7, 4.5))
for ln in VARIANTS:
    h = res[(ln, 1e-2)]
    ax.plot(h["step"], [g[0] for g in h["grad"]], color=COLORS[ln], alpha=0.8, lw=1, label=NAME[ln])
ax.set_title("(e) 학습률 0.01, 학습하는 동안 블록 1의 기울기 크기")
ax.set_xlabel("step"); ax.set_ylabel("기울기 크기 (L2)"); ax.set_yscale("log"); plain_log(ax); ax.legend()
save(fig, "layernorm_e_grad_train.png")

# (c)
fig, ax = plt.subplots(figsize=(7, 4.5))
for ln in VARIANTS:
    ax.plot(range(1, L + 1), peak0[ln], "o-", color=COLORS[ln], label=NAME[ln])
ax.axhline(1 / 33, color="gray", ls=":", label="모든 토큰을 똑같이 볼 때 (약 0.03)")
ax.set_title("(c) 학습 전, 블록마다 어텐션 가중치의 최댓값 (16블록)")
ax.set_xlabel("블록 (1 = 입력 쪽)"); ax.set_ylabel("가장 큰 어텐션 가중치 (평균)"); ax.legend(fontsize=8)
save(fig, "layernorm_c_attn.png")

# (d)
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
for j, lr in enumerate(LRS):
    ax = axes[j]
    for ln in VARIANTS:
        h = res[(ln, lr)]
        ax.plot(h["val_step"], h["val"], "o-", color=COLORS[ln], label=NAME[ln])
    ax.set_title(f"(g) 학습률 {lr:g}, val loss"); ax.set_xlabel("step"); ax.set_ylabel("val loss"); ax.legend()
save(fig, "layernorm_g_loss_lr.png")
