"""e5_2 그림: e5_2_shortcut_gain.json -> e5_2_fig_position.png, e5_2_fig_kind.png"""
import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"]
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "e5_2_shortcut_gain.json").read_text(encoding="utf-8"))["runs"]
SEEDS = sorted({int(k.split("_s")[1]) for k in R})
ARCH = {  # 이름, 색, 선 모양
    "none": ("어텐션만 (잔차·LN 없음, Day 5형)", "#9e9e9e", "--"),
    "ln": ("LN + 어텐션", "#e8833a", "--"),
    "res": ("잔차 + 어텐션", "#59a14f", "-"),
    "res_ln": ("잔차 + LN + 어텐션 (Day 6형)", "#2a7ab9", "-"),
}


def gain_pos(a, s):
    b, v = R[f"base_s{s}"]["by_pos"], R[f"{a}_s{s}"]["by_pos"]
    return [x - y for x, y in zip(b, v)]


def smooth(v, w=4):
    return [st.mean(v[max(0, i - w): i + w + 1]) for i in range(len(v))]


def style(ax):
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ---------------- 그림 1: 위치별 도움
fig, (a, b) = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1.6, 1]})
T = len(R["base_s0"]["by_pos"])
a.axhspan(-1, 0, color="#c0392b", alpha=0.06)
a.text(127, -0.04, "손해 구역: 앞을 못 보는 모델보다 못 맞힘\n(가진 정보를 제대로 못 씀)", ha="right", va="top", fontsize=9.5, color="#a33")
a.axhline(0, color="#333", lw=1)
for k, (name, col, ls) in ARCH.items():
    per = [smooth(gain_pos(k, s)) for s in SEEDS]
    lo = [min(x) for x in zip(*per)]; hi = [max(x) for x in zip(*per)]; mu = [st.mean(x) for x in zip(*per)]
    a.fill_between(range(T), lo, hi, color=col, alpha=0.18, lw=0)
    a.plot(range(T), mu, color=col, lw=2.4, ls=ls, label=name)
    raw0 = [gain_pos(k, s)[0] for s in SEEDS]
    a.plot(0, st.mean(raw0), "o", ms=8, color=col, mec="white", mew=1.2, zorder=5)
a.annotate("위치 0: 앞 토큰이 하나도 없음\n잔차 없으면 −0.75, 잔차 있으면 −0.09",
           xy=(1.5, -0.72), xytext=(14, -0.62), fontsize=9.5, arrowprops=dict(arrowstyle="->", color="#555"))
a.set_xlim(-2, 128); a.set_ylim(-0.85, 0.42)
a.set_xlabel("창 안의 위치 (= 볼 수 있는 앞 토큰 수)")
a.set_ylabel("도움 = log( p_어텐션 / p_기준 )")
a.set_title("① 잔차가 없으면 앞 토큰이 적을 때 손해, 잔차가 있으면 손해가 거의 사라진다", fontsize=11.5, fontweight="bold")
a.legend(fontsize=9, loc="lower right", bbox_to_anchor=(1, 0.08))
style(a)

segs = [("위치 0", 0, 1), ("1–9", 1, 10), ("10–39", 10, 40), ("40–127", 40, 128)]
w = 0.2
for i, (k, (name, col, ls)) in enumerate(ARCH.items()):
    for j, (lab, lo_, hi_) in enumerate(segs):
        vals = [st.mean(gain_pos(k, s)[lo_:hi_]) for s in SEEDS]
        x = j + (i - 1.5) * w
        b.bar(x, st.mean(vals), width=w, color=col, alpha=0.85 if ls == "-" else 0.55)
        b.vlines(x, min(vals), max(vals), color="#222", lw=1)
b.axhline(0, color="#333", lw=1)
b.set_xticks(range(len(segs))); b.set_xticklabels([s[0] for s in segs])
b.set_ylabel("도움 (시드 3개 평균, 세로선 = 범위)")
b.set_title("② 구간별 평균: LN은 손해를 못 없애고, 잔차가 없앤다", fontsize=11.5, fontweight="bold")
style(b)
fig.suptitle("5-2 보완: 어텐션은 언제 돕고, 잔차는 무슨 역할을 하나", fontsize=15, fontweight="bold")
fig.text(0.5, 0.905, "Light 데이터 · 1층 · 차원 128 · 헤드 16 · 1500 step · 시드 0·1·2  ·  띠 = 시드 범위 (5칸 이동 평균)",
         ha="center", fontsize=10.5, color="#444")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(HERE / "e5_2_fig_position.png", dpi=160)

# ---------------- 그림 2: 토큰 종류별
kinds = ["단어 첫 조각", "숫자", "공백", "단어 안 조각", "문장부호", "자모 (ㅋㅋ, ㅠㅠ)"]
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.2, 1]})
y = range(len(kinds))
for off, k, col, name in ((-0.18, "none", "#9e9e9e", "잔차·LN 없음 (Day 5형)"), (0.18, "res_ln", "#2a7ab9", "잔차 + LN (Day 6형)")):
    mu, lo, hi = [], [], []
    for kd in kinds:
        vals = [R[f"base_s{s}"]["by_kind"][kd]["loss"] - R[f"{k}_s{s}"]["by_kind"][kd]["loss"] for s in SEEDS]
        mu.append(st.mean(vals)); lo.append(min(vals)); hi.append(max(vals))
    a.barh([i + off for i in y], mu, height=0.34, color=col, label=name)
    a.hlines([i + off for i in y], lo, hi, color="#222", lw=1)
a.axvline(0, color="#333", lw=1)
n = R["base_s0"]["by_kind"]
a.set_yticks(list(y)); a.set_yticklabels([f"{kd} (n={n[kd]['n']:,})" for kd in kinds]); a.invert_yaxis()
a.set_xlabel("도움 (시드 3개 평균, 가로선 = 범위)")
a.set_title("① 다음에 올 토큰 종류별 도움", fontsize=11.5, fontweight="bold")
a.legend(fontsize=9, loc="lower right"); style(a)

for kd in kinds:
    bl = st.mean(R[f"base_s{s}"]["by_kind"][kd]["loss"] for s in SEEDS)
    g = st.mean(R[f"base_s{s}"]["by_kind"][kd]["loss"] - R[f"res_ln_s{s}"]["by_kind"][kd]["loss"] for s in SEEDS)
    b.plot(bl, g, "o", ms=10, color="#2a7ab9")
    b.annotate(kd, (bl, g), textcoords="offset points", xytext=(7, 4), fontsize=9.5)
b.axhline(0, color="#333", lw=1)
b.set_xlabel("기준 모델 손실 (지금 토큰만 보고 맞힐 때, 클수록 어려움)")
b.set_ylabel("도움 (잔차 + LN)")
b.set_title("② 원래 어렵다고 앞 문맥이 더 돕는 건 아니다", fontsize=11.5, fontweight="bold")
b.set_xlim(3.8, 7.2); style(b)
fig.suptitle("어떤 토큰을 맞힐 때 앞 문맥이 도움이 되나", fontsize=15, fontweight="bold")
fig.text(0.5, 0.905, "Light 데이터 · 1층 · 차원 128 · 헤드 16 · 시드 0·1·2  ·  토큰 종류 = 맞혀야 할 정답 토큰의 종류",
         ha="center", fontsize=10.5, color="#444")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(HERE / "e5_2_fig_kind.png", dpi=160)
print("ok")
