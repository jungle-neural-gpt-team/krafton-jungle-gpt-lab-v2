"""차원 × 블록 조합 (e7_width_compare.png)

d128: L2 = e7_block_runs.json, L4~L16 = e7_block_d128_h4_seed0.json (1500 step, 100 step마다 평가)
d192: e7_d192_h4_blocks.json (1500 step, 50), d256: e7_d256_h4_blocks.json (1000 step, 50),
d384: e7_d384_h4_blocks.json (800 step, 25), d512: e7_d512_h4_blocks.json (500 step, 20),
d768: e7_d768_h4_blocks.json (400 step, 20, 블록 4·8만). 모두 헤드 4, seed 0, 최저 검증 손실(best).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"]
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent


def load(*names):
    out = {}
    for n in names:
        p = HERE / n
        if p.exists():
            out.update(json.loads(p.read_text(encoding="utf-8"))["runs"])
    return {v["n_layers"]: v for v in out.values() if v["seed"] == 0}


D = {128: load("e7_block_runs.json", "e7_block_d128_h4_seed0.json"),
     192: load("e7_d192_h4_blocks.json"), 256: load("e7_d256_h4_blocks.json"), 384: load("e7_d384_h4_blocks.json"),
     512: load("e7_d512_h4_blocks.json"), 768: load("e7_d768_h4_blocks.json")}
D = {d: v for d, v in D.items() if v}
Ls = [2, 4, 8, 16]
dims = sorted(D)
COL = {128: "#9ecae1", 192: "#4292c6", 256: "#8e44ad", 384: "#c0392b", 512: "#e67e22", 768: "#7f8c8d"}

fig, (a, b) = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw={"width_ratios": [1, 1.2]})

# ① 열지도
grid = [[D[d][L]["best_val"] if L in D[d] else float("nan") for L in Ls] for d in dims]
im = a.imshow(grid, cmap="viridis_r", aspect="auto", origin="lower")
for i, d in enumerate(dims):
    for j, L in enumerate(Ls):
        if L in D[d]:
            r = D[d][L]
            a.text(j, i, f"{r['best_val']:.3f}\n{r['best_step']} step", ha="center", va="center", fontsize=9.5,
                   color="white" if r["best_val"] > 4.83 else "black")
a.set_xticks(range(len(Ls))); a.set_xticklabels([f"{L}개" for L in Ls])
a.set_yticks(range(len(dims))); a.set_yticklabels([f"차원 {d}" for d in dims])
a.set_xlabel("블록 수")
a.set_title("① 블록은 8개쯤, 차원은 384~512쯤에서 멈춘다", fontsize=12, fontweight="bold")
fig.colorbar(im, ax=a, fraction=0.046, pad=0.03, label="최저 검증 손실 (낮을수록 좋음)")

# ② 파라미터 수 대 최저 손실
for d in dims:
    xs = [D[d][L]["params"] / 1e6 for L in Ls if L in D[d]]
    ys = [D[d][L]["best_val"] for L in Ls if L in D[d]]
    b.plot(xs, ys, "-o", ms=7, lw=2.5, color=COL[d])
    for L, x, y in zip([L for L in Ls if L in D[d]], xs, ys):
        b.annotate(f"{L}", (x, y), textcoords="offset points", xytext=(4, 5), fontsize=8.5, color=COL[d])
    if d == 512:   # 384·768 이름과 겹치지 않게 첫 점 왼쪽에 둔다
        b.text(xs[0] / 1.12, ys[0] + 0.002, f"차원 {d}", color=COL[d], fontsize=10.5, fontweight="bold",
               va="center", ha="right")
    else:
        dy = -0.005 if d == 384 else 0
        b.text(xs[-1] * 1.08, ys[-1] + dy, f"차원 {d}", color=COL[d], fontsize=10.5, fontweight="bold", va="center")
b.axvspan(3.3, 4.5, color="#f1c40f", alpha=0.15)
b.text(3.85, 4.745, "약 4M\n같은 크기", ha="center", fontsize=9, color="#7a6200")
b.set_xscale("log")
b.set_xticks([1, 2, 4, 8, 16, 30, 60]); b.set_xticklabels(["1M", "2M", "4M", "8M", "16M", "30M", "60M"])
b.set_xlabel("파라미터 수 (로그 축) · 점 옆 숫자 = 블록 수"); b.set_ylabel("최저 검증 손실")
b.set_xlim(0.55, 110)
b.set_title("② 같은 크기라면 좁고 깊은 쪽(차원 128 · 블록 16)이 가장 불리하다", fontsize=12, fontweight="bold")
b.grid(alpha=0.25)
for side in ("top", "right"):
    b.spines[side].set_visible(False)

fig.suptitle("차원 × 블록 수 조합", fontsize=15, fontweight="bold")
fig.text(0.5, 0.905, "Light 데이터 · 헤드 4 · seed 0 · 빈 칸 = 실행 안 함 · 칸/점 = 각 모델의 최저 검증 손실 (학습 step과 평가 간격은 차원마다 다름)",
         ha="center", fontsize=10.5, color="#444")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(HERE / "e7_width_compare.png", dpi=160)
print("ok")
