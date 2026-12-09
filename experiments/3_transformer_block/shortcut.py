# 숏컷 연결이 없으면 블록을 깊게 쌓았을 때 무엇이 달라지는가
# 2-1. 교재 그림 4-12 재현: 층 정규화 없는 작은 신경망(3→3→3→3→3→1, GELU), 숏컷 있음 vs 없음
#      입력 [1, 0, -1], 정답 0, MSE loss, seed 123. 층마다 가중치 기울기 절댓값 평균 (교재와 같은 방법)
#      층을 5개 / 20개로 늘려서도 본다.
# 2-2. 우리 GPT: 숏컷 있음 (과제 구조) vs 없음. 층 정규화는 둘 다 사전 층 정규화.
#      블록 2 / 8 / 16, Light 설정, 400 step, lr 3e-4, 기울기 자르기 없음
#      측정: 첫 step 블록별 기울기, 학습 중 블록 1 기울기 (16블록), val loss
import torch
from torch import nn
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from small_gpt_variants import *
from src.model import GELU
plt = setup_plot()
COLORS = {True: "tab:blue", False: "tab:red"}
NAME = {True: "숏컷 연결 있음", False: "숏컷 연결 없음"}


# ---------- 2-1. 교재 그림 4-12 ----------
class DeepNet(nn.Module):
    def __init__(self, sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList([nn.Sequential(nn.Linear(sizes[i], sizes[i + 1]), GELU())
                                     for i in range(len(sizes) - 1)])

    def forward(self, x):
        for layer in self.layers:
            out = layer(x)
            x = x + out if (self.use_shortcut and x.shape == out.shape) else out
        return x


def book_grads(n_layers, sc):
    torch.manual_seed(123)
    m = DeepNet([3] * n_layers + [1], sc)
    loss = nn.MSELoss()(m(torch.tensor([[1., 0., -1.]])), torch.tensor([[0.]]))
    loss.backward()
    return [layer[0].weight.grad.abs().mean().item() for layer in m.layers]


book = {}
for n in [5, 20]:
    for sc in [True, False]:
        book[(n, sc)] = book_grads(n, sc)
        print(f"[교재 신경망 {n}층, {NAME[sc]}] 층별 기울기: " + " ".join(f"{g:.6f}" for g in book[(n, sc)]), flush=True)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for j, n in enumerate([5, 20]):
    ax = axes[j]
    for sc in [True, False]:
        ax.plot(range(1, n + 1), book[(n, sc)], "o-", color=COLORS[sc], label=NAME[sc])
    ax.set_title(f"(a) 교재 그림 4-12 신경망, 층 {n}개: 층마다 기울기 크기")
    ax.set_xlabel("층 (1 = 입력 쪽)"); ax.set_ylabel("기울기 절댓값 평균"); ax.set_yscale("log"); plain_log(ax); ax.legend()
save(fig, "shortcut_a_book.png")

# ---------- 2-2. 우리 GPT ----------
STEPS, DEPTHS = 400, [2, 8, 16]
train_loader, val_loader = get_loaders()
res = {}
for L in DEPTHS:
    for sc in [True, False]:
        torch.manual_seed(123)
        h = train(ExpGPT(CFG, L, shortcut=sc), train_loader, val_loader, STEPS)
        res[(sc, L)] = h
        g0 = h["grad"][0]
        print(f"[GPT {NAME[sc]} 블록 {L}] 첫 step 기울기 블록1 {g0[0]:.4f} / 마지막 블록 {g0[-1]:.4f} | "
              f"400 step 블록1 기울기 {h['grad'][-1][0]:.6f} | val loss {h['val'][0]:.3f} → {h['val'][-1]:.3f}", flush=True)

fig, ax = plt.subplots(figsize=(7, 4.5))
for sc in [True, False]:
    ax.plot(range(1, 17), res[(sc, 16)]["grad"][0], "o-", color=COLORS[sc], label=NAME[sc])
ax.set_title("(b) 우리 GPT 16블록: 첫 step, 블록마다 기울기 크기")
ax.set_xlabel("블록 (1 = 입력 쪽)"); ax.set_ylabel("기울기 크기 (L2)"); ax.set_yscale("log"); plain_log(ax); ax.legend()
save(fig, "shortcut_b_grad_first.png")

fig, ax = plt.subplots(figsize=(7, 4.5))
for sc in [True, False]:
    h = res[(sc, 16)]
    ax.plot(h["step"], smooth([g[0] for g in h["grad"]]), color=COLORS[sc], label=NAME[sc])
ax.set_title("(c) 우리 GPT 16블록: 학습하는 동안 블록 1의 기울기 크기")
ax.set_xlabel("step"); ax.set_ylabel("기울기 크기 (L2)"); ax.set_yscale("log"); plain_log(ax); ax.legend()
save(fig, "shortcut_c_grad_train.png")

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
for j, L in enumerate(DEPTHS):
    ax = axes[j]
    for sc in [True, False]:
        h = res[(sc, L)]
        ax.plot(h["val_step"], h["val"], "o-", color=COLORS[sc], label=NAME[sc])
    ax.set_title(f"(d) 우리 GPT 블록 {L}개, val loss"); ax.set_xlabel("step"); ax.set_ylabel("val loss"); ax.legend()
save(fig, "shortcut_d_loss.png")
