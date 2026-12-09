# head_dim이 작으면 쿼리가 "고를 수 없는" 토큰이 생기나?
# 어텐션 가중치 = softmax(q·k / √head_dim). k(키)는 고정하고 q(쿼리)만 학습시켜서, 원하는 토큰 하나에 주는 비율을 최대로 키운다.
#   왼쪽: PR #15의 예시 키 그대로. "나는"에 주는 비율을 얼마나 키울 수 있나 (head_dim 1 vs 2)
#   오른쪽: 무작위 키 16개. head_dim 1/2/4/8/16에서 16개 중 몇 개를 "가장 많이 보는 토큰"으로 만들 수 있나
#   python experiments/2_attention/head_dim_pick.py
import os
import torch
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
STEPS, LR = 2000, 0.05


def train_q(keys, target, steps=STEPS, seed=0):
    """keys (n, d) 고정. q만 학습해서 target 토큰의 비율을 키운다. 스텝별 비율과 마지막 q를 돌려준다."""
    torch.manual_seed(seed)
    d = keys.shape[1]
    q = (0.1 * torch.randn(d)).requires_grad_()
    opt = torch.optim.Adam([q], lr=LR)
    hist = []
    for _ in range(steps):
        w = torch.softmax(keys @ q / d ** 0.5, dim=0)
        loss = -torch.log(w[target])                 # target 비율이 클수록 loss가 작다
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(w[target].item())
    with torch.no_grad():
        w = torch.softmax(keys @ q / d ** 0.5, dim=0)
    return hist, w, q.detach()


# ---------- 왼쪽: PR #15의 예시 ----------
names = ["나는", "밥을", "먹었다"]
k1 = torch.tensor([[0.5], [-1.0], [2.0]])
k2 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
left = {}
for label, keys in [("head_dim 1", k1), ("head_dim 2", k2)]:
    for t, name in enumerate(names):
        hist, w, q = train_q(keys, t)
        left[(label, name)] = hist
        print(f"[예시 키, {label}] '{name}'만 보도록 q 학습 → '{name}' 비율 {w[t]:.3f} "
              f"(비율: " + ", ".join(f"{n} {x:.3f}" for n, x in zip(names, w.tolist())) +
              f", q = {[round(v, 2) for v in q.tolist()]})", flush=True)

# ---------- 오른쪽: 무작위 키 16개 ----------
N, DIMS, TRIALS = 16, (1, 2, 4, 8, 16), 5
can_pick = {}
for d in DIMS:
    counts = []
    for trial in range(TRIALS):
        g = torch.Generator().manual_seed(100 + trial)
        keys = torch.randn(N, d, generator=g)
        ok = 0
        for t in range(N):
            _, w, _ = train_q(keys, t, steps=1500)
            ok += int(w.argmax().item() == t)        # 그 토큰을 "가장 많이 보는 토큰"으로 만들었나
        counts.append(ok)
    can_pick[d] = counts
    print(f"[무작위 키 {N}개, head_dim {d:2d}] 1등으로 만들 수 있는 토큰 수: {counts} (평균 {sum(counts) / TRIALS:.1f}개)",
          flush=True)

# ---------- 그래프 ----------
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
styles = {"head_dim 1": "--", "head_dim 2": "-"}
for (label, name), hist in left.items():
    color = {"나는": "C0", "밥을": "C1", "먹었다": "C2"}[name]
    axes[0].plot(range(1, len(hist) + 1), hist, ls=styles[label], color=color, label=f"{label}: '{name}'만 보도록")
axes[0].axhline(1 / 3, color="gray", lw=0.8)
axes[0].text(150, 1 / 3 - 0.05, "셋을 똑같이 볼 때 1/3", color="gray", fontsize=8)
axes[0].set_xscale("log")
axes[0].set(xlabel="q 학습 스텝 (로그 눈금)", ylabel="그 토큰에 주는 비율", ylim=(0, 1.02),
            title="예시 키 (점선 = head_dim 1, 실선 = head_dim 2)")
axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8, loc="lower right")

for i, d in enumerate(DIMS):
    axes[1].scatter([i] * TRIALS, can_pick[d], color="C0")
    axes[1].text(i, max(can_pick[d]) + 0.5, f"{sum(can_pick[d]) / TRIALS:.1f}", ha="center", fontsize=9)
axes[1].set_xticks(range(len(DIMS)), [f"head_dim {d}" for d in DIMS])
axes[1].set(ylabel=f"{N}개 중 1등으로 만들 수 있는 토큰 수", ylim=(0, N + 1.5),
            title=f"무작위 키 {N}개 (점 = 키 세트 {TRIALS}개, 숫자 = 평균)")
axes[1].grid(alpha=0.3)
fig.suptitle("Day 5 추가 실험 B · 키는 고정하고 쿼리만 바꿔서, 원하는 토큰을 가장 많이 보게 만들 수 있나")
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", "head_dim_pick.png")
fig.savefig(out, dpi=120)
print("그래프 저장:", out)
