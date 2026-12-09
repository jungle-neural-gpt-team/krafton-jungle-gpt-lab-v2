# 헤드를 계속 늘리면(head_dim이 작아지면) 계속 좋아지나?
# num_heads_toy.py와 같은 문제(앞 숫자 4개를 순서대로 맞히기), 같은 조건에서 헤드 수만 1 / 2 / 4 / 8 / 16으로 바꾼다.
# d_out은 16으로 고정이므로 head_dim = 16 / 헤드 수 = 16 / 8 / 4 / 2 / 1, 파라미터 수는 모두 같다.
#   python experiments/2_attention/head_dim_toy.py
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
import torch
from torch import nn
import matplotlib.pyplot as plt
from src.attention import MultiHeadAttention

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

V, T, D_OUT, B, STEPS, EVAL = 8, 16, 16, 64, 3000, 100      # num_heads_toy.py와 같음
OFFSETS = [1, 2, 3, 4]
S = max(OFFSETS)
HEADS, SEEDS = (1, 2, 4, 8, 16), range(3)
COLORS = {1: "C1", 2: "C2", 4: "C0", 8: "C4", 16: "C3"}


def targets(x):
    return torch.stack([x[:, S - o:T - o] for o in OFFSETS], dim=-1)


class Toy(nn.Module):                    # num_heads_toy.py와 같은 모델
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


def evaluate(m, n=1000):
    """4개 모두 정답 비율, 그리고 각 헤드가 한 토큰에 준 가장 큰 비율(헤드마다 평균)."""
    with torch.no_grad():
        x = torch.randint(0, V, (n, T))
        logits, w = m(x, weights=True)
        acc = (logits[:, S:].argmax(-1) == targets(x)).all(-1).float().mean().item()
        peak = w[:, :, S:, :].max(-1).values.mean().item()   # 채점하는 위치들에서, 가장 많이 본 토큰의 비율
    return acc, peak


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
                hist.append(evaluate(m)[0])
        acc, peak = evaluate(m)
        first90 = next((i * EVAL for i, a in enumerate(hist) if a >= 0.9), None)
        results[(heads, seed)] = dict(hist=hist, acc=acc, peak=peak, first90=first90)
        print(f"헤드 {heads:2d}개 (head_dim {D_OUT // heads:2d}, 파라미터 {n_params}개) · seed {seed}: "
              f"4개 모두 정답 {acc*100:5.1f}% · 처음 90% 넘은 스텝 {first90} · 가장 많이 본 토큰 비율 평균 {peak:.2f}",
              flush=True)

steps = [i * EVAL for i in range(len(results[(1, 0)]["hist"]) - 1)] + [STEPS - 1]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for heads in HEADS:
    for seed in SEEDS:
        axes[0].plot(steps, [a * 100 for a in results[(heads, seed)]["hist"]], color=COLORS[heads], alpha=0.8,
                     label=f"헤드 {heads}개 (head_dim {D_OUT // heads})" if seed == 0 else None)
axes[0].set(xlabel="학습 스텝", ylabel="앞 토큰 4개 모두 정답 (%)", title="정답률 (헤드마다 seed 3개)", ylim=(0, 102))
axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)

xs = range(len(HEADS))
for heads, x in zip(HEADS, xs):
    accs = [results[(heads, s)]["acc"] * 100 for s in SEEDS]
    axes[1].scatter([x] * len(accs), accs, color=COLORS[heads])
    axes[1].text(x, max(accs) + 1.5, f"{sum(accs) / len(accs):.1f}%", ha="center", fontsize=9)
axes[1].set_xticks(list(xs), [f"헤드 {h}개\nhead_dim {D_OUT // h}" for h in HEADS])
axes[1].set(ylabel="3,000 스텝 뒤 4개 모두 정답 (%)", title="마지막 정답률 (점 = seed, 숫자 = 평균)")
axes[1].set_ylim(min(results[(h, s)]["acc"] for h in HEADS for s in SEEDS) * 100 - 5, 103)
axes[1].grid(alpha=0.3)
fig.suptitle("Day 5 추가 실험 A · d_out 16을 헤드 몇 개로 나눌까 (앞 숫자 4개 맞히기)")
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", "head_dim_toy.png")
fig.savefig(out, dpi=120)
print("그래프 저장:", out)
