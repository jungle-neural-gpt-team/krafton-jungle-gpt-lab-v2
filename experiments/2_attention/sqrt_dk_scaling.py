# 어텐션 점수를 √d_k로 나누면 무엇이 달라지나
# 질문: 점수를 √d_k로 나누지 않으면 정말 softmax가 뾰족해지고, 점수로 가는 기울기가 0이 되나?
# 방법: q, k, v를 평균 0·분산 1 랜덤 값으로 만들고 d_k만 바꿔 가며
#       ① softmax 1등 가중치(뾰족함)  ② 점수 칸 중 기울기가 사실상 0(< 1e-6)인 칸의 비율
#       을 "÷√d_k 함" vs "안 함"으로 비교한다. 학습은 하지 않는다(학습 시작 시점 비교).
# 점수 칸의 기울기가 0이면, 그 칸을 만든 q·k(=W_q, W_k)에도 학습 신호가 가지 않는다.
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
import torch
import matplotlib.pyplot as plt
from src.attention_practice import scaled_dot_product_attention

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

B, T = 8, 16                       # 문장 8개, 토큰 16개
D_KS = [2, 16, 64, 256, 1024]      # 키 길이 d_k
SEEDS = range(5)                   # 랜덤 영향을 줄이려고 5번 평균
mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)   # 코잘 마스크
rows_used = slice(T // 2, T)       # 앞 단어가 9~16개인 행만 본다 (첫 행들은 볼 단어가 적어 원래 가중치가 큼)
visible = ~mask[rows_used]         # 그 행들에서 마스크로 가려지지 않은 칸


def run(q, k, v, scale):
    """과제 함수와 같은 계산. softmax에 들어가는 점수의 기울기를 보려고 직접 썼다."""
    scores = q @ k.transpose(-2, -1)
    if scale:
        scores = scores / k.shape[-1] ** 0.5
    scores = scores.masked_fill(mask, -torch.inf).requires_grad_()   # 이 점수의 기울기를 잰다
    w = torch.softmax(scores, dim=-1)
    return w @ v, w, scores


rows = []
print(f"{'d_k':>5} | {'1등 가중치  나눔 / 안 나눔':>22} | {'기울기≈0인 점수 칸  나눔 / 안 나눔':>28}")
for d in D_KS:
    res = {}
    for scale in (True, False):
        top_w, dead = [], []
        for s in SEEDS:
            torch.manual_seed(s)
            q, k, v = torch.randn(B, T, d), torch.randn(B, T, d), torch.randn(B, T, d)
            z, w, scores = run(q, k, v, scale)
            if scale:   # 직접 쓴 계산이 과제 함수와 같은지 확인
                z_ref, _ = scaled_dot_product_attention(q, k, v, mask=mask)
                assert torch.allclose(z, z_ref, atol=1e-6)
            loss = ((z - torch.randn_like(z)) ** 2).mean()   # 아무 정답이나 정해서 가까워지게
            loss.backward()
            g = scores.grad[:, rows_used][visible.expand(B, -1, -1)].abs()
            top_w.append(w[:, rows_used].max(dim=-1).values.mean().item())
            dead.append((g < 1e-6).float().mean().item() * 100)
        res[scale] = (sum(top_w) / len(SEEDS), sum(dead) / len(SEEDS))
    rows.append((d, *res[True], *res[False]))
    print(f"{d:>5} | {res[True][0]:>10.3f} / {res[False][0]:<10.3f} | {res[True][1]:>12.0f}% / {res[False][1]:<5.0f}%")
print("\n참고: 앞 단어 9~16개를 완전히 고르게 보면 1등 가중치는 0.06~0.11")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
x = [r[0] for r in rows]
axes[0].plot(x, [r[1] for r in rows], "o-", label="÷√d_k 함 (과제 함수)")
axes[0].plot(x, [r[3] for r in rows], "s--", label="안 함")
axes[0].set(xscale="log", xlabel="키 길이 d_k", ylabel="softmax 1등 가중치 (행 평균)",
            title="뾰족함: 1.0에 가까울수록 한 단어에 몰림", ylim=(0, 1.05))
axes[1].plot(x, [r[2] for r in rows], "o-", label="÷√d_k 함 (과제 함수)")
axes[1].plot(x, [r[4] for r in rows], "s--", label="안 함")
axes[1].set(xscale="log", xlabel="키 길이 d_k", ylabel="기울기가 사실상 0인 점수 칸 (%)",
            title="학습 신호: 높을수록 W_q, W_k가 못 배움", ylim=(0, 100))
for ax in axes:
    ax.set_xticks(x, [str(v) for v in x])
    ax.legend()
fig.suptitle("실험 A · ÷√d_k 유무 비교 (학습 전, 랜덤 q·k·v, B=8, T=16, 코잘 마스크)")
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", "sqrt_dk_scaling.png")
fig.savefig(out, dpi=120)
print("그래프 저장:", out)
