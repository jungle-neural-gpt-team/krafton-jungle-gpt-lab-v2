# 헤드 수에 따라 "여러 토큰을 동시에 따로 보기"가 달라지나 (작은 문제, GPT 아님)
# 질문: 한 토큰이 앞 토큰 여러 개의 정보를 각각 따로 가져와야 할 때, 헤드 1개는 힘들고 여러 개는 쉬운가?
# 문제: 숫자 토큰 0~7이 무작위로 이어진 문장. 위치 t에서 앞 토큰 4개(t-1, t-2, t-3, t-4)의 값을 각각 맞힌다.
#       4개 모두 맞아야 "정답"으로 친다.
# 비교: 우리 MultiHeadAttention(d_out=16)을 그대로 쓰고 num_heads만 1 / 2 / 4로 바꾼다. 나머지는 전부 같다.
#       (d_out이 같으므로 파라미터 수도 같다.)
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
import torch
from torch import nn
import matplotlib.pyplot as plt
from src.attention import MultiHeadAttention

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

V, T, D_OUT, B, STEPS, EVAL = 8, 16, 16, 64, 3000, 100
OFFSETS = [1, 2, 3, 4]          # 맞혀야 하는 앞 토큰: 1칸 앞, 2칸 앞, 3칸 앞, 4칸 앞
S = max(OFFSETS)                # 앞 토큰이 4개 다 있는 위치부터 채점
HEADS, SEEDS = (1, 2, 4), range(3)


def targets(x):                 # (n, T-S, 4): 각 위치의 앞 토큰 4개
    return torch.stack([x[:, S - o:T - o] for o in OFFSETS], dim=-1)


class Toy(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.tok = nn.Embedding(V, D_OUT)
        self.pos = nn.Embedding(T, D_OUT)
        self.att = MultiHeadAttention(D_OUT, D_OUT, T, 0.0, num_heads=heads)
        self.out = nn.Sequential(nn.Linear(D_OUT, 128), nn.ReLU(), nn.Linear(128, V * len(OFFSETS)))

    def forward(self, x, weights=False):
        h = self.tok(x) + self.pos(torch.arange(T))
        z, w = self.att(h, return_attention_weights=True)
        logits = self.out(z).view(x.shape[0], T, len(OFFSETS), V)
        return (logits, w) if weights else logits


def all4_acc(m, n=1000):
    with torch.no_grad():
        x = torch.randint(0, V, (n, T))
        return (m(x)[:, S:].argmax(-1) == targets(x)).all(-1).float().mean().item()


results = {}
for heads in HEADS:
    n_params = sum(p.numel() for p in Toy(heads).parameters())
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = Toy(heads)
        opt = torch.optim.Adam(m.parameters(), lr=3e-3)
        hist = []
        for step in range(STEPS):
            x = torch.randint(0, V, (B, T))
            loss = nn.functional.cross_entropy(m(x)[:, S:].reshape(-1, V), targets(x).reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            if step % EVAL == 0 or step == STEPS - 1:
                hist.append(all4_acc(m))
        first90 = next((i * EVAL for i, a in enumerate(hist) if a >= 0.9), None)
        results[(heads, seed)] = (hist, m)
        print(f"헤드 {heads}개 (파라미터 {n_params}개) · seed {seed}: 4개 모두 정답 {hist[-1]*100:.1f}%"
              f" · 처음 90% 넘은 스텝 {first90}")

# 예시 문장 하나에서 위치 Q의 토큰이 앞 토큰들을 얼마씩 보는지
torch.manual_seed(123)
xe = torch.randint(0, V, (1, T))
Q = 10
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
steps = [i * EVAL for i in range(len(results[(1, 0)][0]) - 1)] + [STEPS - 1]
for heads, color in zip(HEADS, ("C1", "C2", "C0")):
    for seed in SEEDS:
        axes[0].plot(steps, [a * 100 for a in results[(heads, seed)][0]], color=color, alpha=0.8,
                     label=f"헤드 {heads}개" if seed == 0 else None)
axes[0].set(xlabel="학습 스텝", ylabel="앞 토큰 4개 모두 정답 (%)", title="정답률 (헤드마다 seed 3개)", ylim=(0, 102))
axes[0].legend()
for ax, heads in zip(axes[1:], (1, 4)):
    _, w = results[(heads, 0)][1](xe, weights=True)
    width = 0.8 / heads
    for h in range(heads):
        ax.bar([p - 0.4 + width * (h + 0.5) for p in range(Q + 1)], w[0, h, Q, :Q + 1].detach(),
               width=width, label=f"head{h+1}")
    ax.set_xticks(range(Q + 1), [f"{p}" for p in range(Q + 1)])
    ax.set(xlabel=f"앞 토큰 위치 (정답은 {Q-4}~{Q-1})", ylabel="어텐션 가중치", ylim=(0, 1.05),
           title=f"헤드 {heads}개: 위치 {Q}의 토큰이 앞 토큰을 보는 비율")
    ax.legend(fontsize=8)
fig.suptitle("Day 5 확인 실험 · 앞 토큰 4개를 각각 맞히기 (d_out 16 고정, 헤드 수만 1 / 2 / 4)")
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", "num_heads_toy.png")
fig.savefig(out, dpi=120)
print("그래프 저장:", out)
for heads in (1, 4):
    _, w = results[(heads, 0)][1](xe, weights=True)
    for h in range(heads):
        r = w[0, h, Q, :Q + 1].detach()
        print(f"헤드 {heads}개 · head{h+1}: " + ", ".join(f"위치{p} {r[p]:.2f}" for p in range(Q - 4, Q)) +
              f" | 나머지 합 {1 - r[Q-4:Q].sum():.2f}")
