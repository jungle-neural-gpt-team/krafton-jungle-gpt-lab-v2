# 드롭아웃은 실제로 무엇을 막나 (작은 신경망 실험, GPT 아님)
# 질문: 드롭아웃이 "과대적합을 막는다"는 게 실제로 어떤 모습인가?
# 방법: 정답 곡선 y = sin(3x)에 노이즈를 섞은 점 20개만 주고, 필요 이상으로 큰 신경망을 오래 학습시킨다.
#       dropout 0 vs 0.3에서 train loss(본 데이터)와 val loss(처음 보는 데이터)를 비교하고,
#       학습이 끝난 뒤 모델이 그린 곡선도 함께 본다. 평가할 때는 model.eval()로 드롭아웃을 끈다.
import os
import torch
from torch import nn
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

torch.manual_seed(0)
N_TRAIN, NOISE, STEPS = 20, 0.3, 4000
x_tr = torch.rand(N_TRAIN, 1) * 2 - 1
y_tr = torch.sin(3 * x_tr) + NOISE * torch.randn_like(x_tr)   # 훈련 데이터: 점 20개 (노이즈 포함)
x_va = torch.linspace(-1, 1, 200).unsqueeze(1)
y_va = torch.sin(3 * x_va)                                     # 처음 보는 데이터: 노이즈 없는 진짜 곡선


def make_model(p):
    torch.manual_seed(1)   # 두 모델의 시작 가중치를 같게
    return nn.Sequential(nn.Linear(1, 256), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(256, 256), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(256, 1))


results = {}
for p in (0.0, 0.3):
    model = make_model(p)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    hist_tr, hist_va = [], []
    for step in range(STEPS):
        model.train()                                   # 드롭아웃 켬
        loss = ((model(x_tr) - y_tr) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 20 == 0:
            model.eval()                                # 드롭아웃 끔 (평가)
            with torch.no_grad():
                hist_tr.append(((model(x_tr) - y_tr) ** 2).mean().item())
                hist_va.append(((model(x_va) - y_va) ** 2).mean().item())
    model.eval()
    with torch.no_grad():
        curve = model(x_va).squeeze()
    results[p] = (hist_tr, hist_va, curve)
    best = min(hist_va)
    print(f"dropout {p}: 마지막 train loss {hist_tr[-1]:.4f} | 마지막 val loss {hist_va[-1]:.4f} "
          f"(가장 낮았던 val {best:.4f}, 스텝 {hist_va.index(best) * 20})")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
steps = [i * 20 for i in range(len(results[0.0][0]))]
for ax, p in zip(axes[:2], (0.0, 0.3)):
    tr, va, _ = results[p]
    ax.plot(steps, tr, label="train loss (본 데이터)")
    ax.plot(steps, va, label="val loss (처음 보는 데이터)")
    ax.set(yscale="log", xlabel="학습 스텝", ylabel="MSE loss", title=f"dropout {p}", ylim=(5e-4, 1))
    ax.legend()
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))   # 로그 축 눈금을 0.01처럼 표시
ax = axes[2]
ax.scatter(x_tr, y_tr, color="black", s=15, label="훈련 점 20개 (노이즈 포함)", zorder=3)
ax.plot(x_va, y_va, color="gray", lw=2, label="진짜 곡선 sin(3x)")
ax.plot(x_va, results[0.0][2], label="dropout 0이 그린 곡선")
ax.plot(x_va, results[0.3][2], label="dropout 0.3이 그린 곡선")
ax.set(title="학습 끝난 뒤 모델이 그린 곡선", xlabel="x", ylabel="y")
ax.legend(fontsize=8)
fig.suptitle("실험 B1 · 드롭아웃 0 vs 0.3 (점 20개, 큰 신경망, 4000 스텝)")
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", "dropout_toy.png")
fig.savefig(out, dpi=120)
print("그래프 저장:", out)
