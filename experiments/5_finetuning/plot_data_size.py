# 감성 학습 리뷰 수를 늘리면 정확도가 얼마나 오르나 (Colab T4에서 학습)
#   최종 분류 설정(전체 학습, 학습률 5e-5, batch 8, dropout 0.1, 3 epoch, seed 2)에서 n_train만 바꾼다.
#   validation 2천 개, test 1만 개는 그대로.
#   학습(Colab): FINETUNE_RES=... FOUNDATION=... python experiments/5_finetuning/run.py data_n{N} 2 scope=full lr=5e-5 batch=8 n_train={N} eval_every={N/8*3/36}
#   그래프: python experiments/5_finetuning/plot_data_size.py → plots/data_size.png, results/data_size.txt
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

NS = [10000, 30000, 60000, 137996]
runs = {n: json.load(open(os.path.join(RES, f"data_n{n}_s2.json"), encoding="utf-8")) for n in NS}
cpu = json.load(open(os.path.join(RES, "full_s2.json"), encoding="utf-8")) if os.path.exists(os.path.join(RES, "full_s2.json")) else None

lines = ["감성 학습 리뷰 수별 test 정확도 (전체 학습, 학습률 5e-5, batch 8, 3 epoch, seed 2, Colab T4)"]
for n, r in runs.items():
    lines.append(f"  리뷰 {n:>7,}개 | step {r['steps_per_epoch'] * 3:>6,} | 검증 최고 {max(r['hist']['val_acc']) * 100:.1f}% "
                 f"| 마지막 검증 {r['hist']['val_acc'][-1] * 100:.1f}% | test {r['test_acc'] * 100:.2f}% | 학습 {r['train_time'] / 60:.1f}분")
last_p = os.path.join(RES, "data_last_n137996_s1.json")      # 교재 방식 범위(마지막 블록+norm+head, lr 1e-3, batch 16, seed 1)로 리뷰 전부
last = json.load(open(last_p, encoding="utf-8")) if os.path.exists(last_p) else None
if last:
    lines.append(f"  (비교) 교재 방식 범위(마지막 블록+norm+head, 학습률 1e-3, batch 16, seed 1) 리뷰 137,996개 test {last['test_acc'] * 100:.2f}% "
                 f"(리뷰 1만 개 CPU 76.6%) | 학습 {last['train_time'] / 60:.1f}분")
if cpu:
    lines.append(f"  (참고) 같은 설정 리뷰 1만 개 CPU 결과 test {cpu['test_acc'] * 100:.2f}%")
open(os.path.join(RES, "data_size.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
xs = [n / 1000 for n in NS]
ys = [runs[n]["test_acc"] * 100 for n in NS]
a1.plot(xs, ys, marker="o", lw=2, color="#2a78c8")
for x, y in zip(xs, ys):
    a1.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
if last:
    a1.plot([10, 137.996], [76.6, last["test_acc"] * 100], marker="s", lw=1.5, ls="--", color="#e06a1b", label="교재 방식 범위 (마지막 블록+norm+head)")
    for x, y in [(10, 76.6), (137.996, last["test_acc"] * 100)]:
        a1.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, -16), ha="center", color="#e06a1b")
    a1.plot([], [], marker="o", color="#2a78c8", label="전체 학습 (최종)")
    a1.legend(frameon=False, loc="lower right")
a1.set_xscale("log")
a1.set_ylim(75.5, 84.5)
a1.set_xticks(xs)
a1.set_xticklabels([f"{n:,}" for n in NS])
a1.set_xlabel("감성 학습 리뷰 수 (로그 눈금)")
a1.set_ylabel("test 정확도 (%)")
a1.set_title("리뷰를 늘리면 정확도가 오른다", fontsize=11)
a1.grid(alpha=0.3)
colors = ["#9ec5ea", "#5c9fd9", "#2a78c8", "#14457a"]
for c, n in zip(colors, NS):
    h = runs[n]["hist"]
    a2.plot(h["epoch"], [v * 100 for v in h["val_acc"]], color=c, lw=1.8, label=f"리뷰 {n:,}개")
a2.set_xlabel("epoch")
a2.set_ylabel("검증 정확도 (%)")
a2.set_title("학습 중 검증 정확도", fontsize=11)
a2.grid(alpha=0.3)
a2.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "plots", "data_size.png"), dpi=120)
