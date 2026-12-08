"""Day 7 블록 수 실험 핵심 그림 (e7_depth_overview.png). 설명 없이 그림만 봐도 읽히게.

1) d128 L4 vs L16 학습 곡선: 층이 많으면 빨리 내려가고 빨리 다시 오른다
2) 층 수별 최저점 vs 1500 step 값: L8부터 최저점은 같고 다시 오르는 양만 커진다
3) d128 L4 / d128 L16 / d256 L4 곡선: 폭을 넓히면 같은 최저 손실에 더 빨리 닿고 더 크게 오른다
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"]
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent


def load(name):
    p = HERE / name
    return json.loads(p.read_text(encoding="utf-8"))["runs"] if p.exists() else {}


main = {**load("e7_block_runs.json"), **load("e7_block_d128_h4_seed0.json")}
layers = sorted({int(k.split("_L")[1].split("_s")[0]) for k in main})
run = {L: main[f"d128_h4_L{L}_s0"] for L in layers}
w = load("e7_d256_h4_L4.json").get("d256_h4_L4_s0")

BLUE, RED, PURPLE, GRAY = "#2a7ab9", "#c0392b", "#8e44ad", "#555"
YLIM = (4.75, 5.6)


def curve(ax, r, color, name, lw=2.5):
    log = [p for p in r["val_log"] if p["step"] >= 200]
    xs, ys = [p["step"] for p in log], [p["val"] for p in log]
    ax.plot(xs, ys, color=color, lw=lw)
    ax.plot(r["best_step"], r["best_val"], "o", ms=9, color=color, mec="white", mew=1.5, zorder=5)
    ax.text(xs[-1] + 25, ys[-1], name, color=color, fontsize=10.5, fontweight="bold", va="center")
    return xs, ys


fig, (a, b, c) = plt.subplots(1, 3, figsize=(17, 5.4))

# 1) L4 vs L16
curve(a, run[4], BLUE, "블록 4개")
curve(a, run[16], RED, "블록 16개")
a.annotate("1200 step에서 최저 손실,\n그 뒤 과대적합으로 다시 오름", xy=(1440, 4.878), xytext=(820, 5.12),
           fontsize=9.5, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
a.set_ylim(*YLIM); a.set_xlim(150, 1720)
a.set_title("① 블록이 많으면 빨리 내려가고, 과대적합도 빨리 시작된다", fontsize=12, fontweight="bold")

# 2) 최저점 vs 1500 step
xs = list(range(len(layers)))
best = [run[L]["best_val"] for L in layers]
final = [run[L]["final_val"] for L in layers]
for x, bv, fv in zip(xs, best, final):
    if fv - bv > 1e-4:
        b.fill_between([x - 0.18, x + 0.18], bv, fv, color=RED, alpha=0.25, lw=0)
        b.text(x, fv + 0.004, f"+{fv - bv:.2f}", ha="center", fontsize=9, color=RED)
b.plot(xs, best, "-o", color=BLUE, lw=2.5, ms=7)
b.plot(xs, final, "-s", color="#333", lw=2, ms=6)
b.text(len(layers) - 0.85, best[-1] - 0.012, "최저 손실", color=BLUE, fontsize=10, fontweight="bold")
b.text(len(layers) - 0.85, final[-1] + 0.016, "1500 step에서", color="#333", fontsize=10, fontweight="bold")
b.text(2.6, 4.955, "빨간 칸 = 최저 손실 이후\n과대적합으로 다시 오른 양", color=RED, fontsize=9.5)
b.set_xticks(xs); b.set_xticklabels([f"{L}개" for L in layers])
b.set_xlabel("블록 수"); b.set_ylim(4.79, 4.97); b.set_xlim(-0.4, len(layers) - 0.2)
b.set_title("② 8개부터는 최저 손실이 거의 같고, 과대적합으로 오르는 양만 커진다", fontsize=12, fontweight="bold")

# 3) 폭
curve(c, run[4], BLUE, "d128 · 블록 4개", lw=2)
curve(c, run[16], RED, "d128 · 블록 16개", lw=2)
if w:
    curve(c, w, PURPLE, "d256 · 블록 4개", lw=3)
c.axhline(4.81, color=GRAY, ls="--", lw=1)
c.text(160, 4.803, "최저 손실 ≈ 4.81", fontsize=9, color=GRAY, va="top")
c.set_ylim(*YLIM); c.set_xlim(150, 1850)
c.set_title("③ 차원을 256으로 넓히면 같은 최저 손실에 더 빨리 닿고, 과대적합도 더 크다", fontsize=12, fontweight="bold")

for ax in (a, c):
    ax.set_xlabel("학습 step")
for ax in (a, b, c):
    ax.set_ylabel("검증 손실 (낮을수록 좋음)")
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

fig.suptitle("Day 7 블록 수 실험", fontsize=15, fontweight="bold")
fig.text(0.5, 0.915, "차원(d_model) 128 · 헤드 4 · Light 데이터  (③에만 차원 256 추가)  ·  동그라미 = 각 모델의 최저 손실 지점",
         ha="center", fontsize=10.5, color="#444")
fig.tight_layout(rect=(0, 0, 1, 0.91))
fig.savefig(HERE / "e7_depth_overview.png", dpi=160)
print("ok")
