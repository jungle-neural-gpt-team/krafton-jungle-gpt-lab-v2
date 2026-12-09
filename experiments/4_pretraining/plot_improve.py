# 사전 학습 모델 개선 실험(improve_foundation.py) 결과 그래프
#   python experiments/4_pretraining/plot_improve.py   -> experiments/4_pretraining/plots/basic/improve_*.png
import os, json, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "basic")
OUT = os.path.join(HERE, "plots", "basic")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
BASELINE_VAL = 6.318          # Basic 기준 모델(emb 192, lr 3e-4, 2 epoch)의 마지막 val loss

ORDER = ["A", "A_drop0.2_epochs10", "A_drop0.3_epochs10", "A_drop0.3_epochs15",
         "A_drop0.3_epochs20", "A_drop0.3_epochs30", "A_drop0.4_epochs30"]
runs = {n: json.load(open(os.path.join(RES, f"best_{n}.json"), encoding="utf-8")) for n in ORDER}


def label(n):
    c = runs[n]["config"]
    return f"drop {c['drop']}, {c['epochs']} epoch"


# 1) 모든 실험의 val loss 곡선 + 최고 지점
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
for n in ORDER:
    d = runs[n]
    final = n == ORDER[-1]
    line, = axs[0].plot(d["epoch"], d["val"], lw=2.5 if final else 1.2, label=f"{label(n)} (최고 {d['best_val']:.3f})")
    i = d["step"].index(d["best_step"])
    axs[0].plot(d["epoch"][i], d["val"][i], "o", color=line.get_color())
axs[0].axhline(BASELINE_VAL, color="gray", ls="--", lw=1)
axs[0].text(0.3, BASELINE_VAL + 0.02, f"Basic 기준 모델 {BASELINE_VAL}", color="gray", fontsize=8)
axs[0].set_ylim(5.2, 6.5); axs[0].set_xlabel("epoch"); axs[0].set_ylabel("val loss")
axs[0].set_title("val loss (점 = 최고 val, 그때의 가중치를 저장)"); axs[0].grid(alpha=0.3); axs[0].legend(fontsize=8)

# 2) 드롭아웃 0.1 vs 0.4: train(점선)과 val(실선)
for n in ["A", "A_drop0.4_epochs30"]:
    d = runs[n]
    line, = axs[1].plot(d["epoch"], d["val"], lw=2, label=f"{label(n)} val")
    axs[1].plot(d["epoch"], d["train"], ls="--", color=line.get_color(), label=f"{label(n)} train")
axs[1].set_xlabel("epoch"); axs[1].set_ylabel("loss"); axs[1].grid(alpha=0.3); axs[1].legend(fontsize=8)
axs[1].set_title("드롭아웃 0.1 vs 0.4 (실선 = val, 점선 = train)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "improve_curves.png"), dpi=120); plt.close(fig)

# 3) 최종 모델의 학습률 일정 (warmup + cosine)
d = runs["A_drop0.4_epochs30"]
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(d["epoch"], d["lr"])
ax.set_xlabel("epoch"); ax.set_ylabel("학습률"); ax.grid(alpha=0.3)
ax.set_title("최종 모델의 학습률 (warmup 후 cosine으로 감소, 반 epoch마다 기록)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "improve_lr.png"), dpi=120); plt.close(fig)

# 4) 숫자 요약
with open(os.path.join(RES, "improve_summary.txt"), "w", encoding="utf-8") as f:
    for n in ORDER:
        d = runs[n]; i = d["step"].index(d["best_step"])
        f.write(f"{n:22s} 파라미터 {d['params']:,} | 최고 val {d['best_val']:.3f} (epoch {d['epoch'][i]:.1f}) | "
                f"마지막 train {d['train'][-1]:.3f} val {d['val'][-1]:.3f} | {d['time'][-1]:.0f}초\n")
    f.write("\n최종 모델 생성 예시\n")
    for p, s in runs["A_drop0.4_epochs30"]["samples"].items():
        f.write(f"[{p}]\n  항상 1등: {s['greedy']!r}\n  뽑기 T=0.7 top-k 40: {s['sample']!r}\n")
print("saved")
