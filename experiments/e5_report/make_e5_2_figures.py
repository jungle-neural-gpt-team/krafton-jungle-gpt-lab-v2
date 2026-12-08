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
fig, a = plt.subplots(figsize=(9, 5.2))
y = range(len(kinds))
for off, k, col, name in ((-0.18, "none", "#9e9e9e", "숏컷 없음"), (0.18, "res_ln", "#2a7ab9", "숏컷 있음")):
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
a.set_title("다음에 올 토큰 종류별: 앞 문맥의 도움", fontsize=12, fontweight="bold")
a.legend(fontsize=9, loc="lower right"); style(a)

fig.suptitle("지금 토큰이 중요한 예측일수록 숏컷이 있을 때 크게 좋아진다", fontsize=13.5, fontweight="bold")
fig.text(0.5, 0.905, "토큰 종류 = 다음에 맞혀야 할 토큰의 종류 · 시드 3개 평균 · 가로선 = 시드 범위",
         ha="center", fontsize=10.5, color="#444")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(HERE / "e5_2_fig_kind.png", dpi=160)
print("ok")

# ---------------- 그림 3: 잔차 없는 모델의 도움 = 문맥 이득 − 지금 토큰을 잃은 손해
def mean_gain(a, t):
    return st.mean(gain_pos(a, s)[t] for s in SEEDS)


TT = 61
xs = list(range(TT))
ctx = [mean_gain("res_ln", 0)] + smooth([mean_gain("res_ln", t) for t in range(128)], 2)[1:TT]
net = [mean_gain("none", 0)] + smooth([mean_gain("none", t) for t in range(128)], 2)[1:TT]
loss = [c - n for c, n in zip(ctx, net)]
fig, ax = plt.subplots(figsize=(10, 5.4))
ax.axhline(0, color="#333", lw=1, label="_")
ax.plot(xs, ctx, color="#2a7ab9", lw=2.8)
ax.plot(xs, loss, color="#c0392b", lw=2.8)
ax.plot(xs, net, color="#555", lw=2.8, ls="--")
cross = next(t for t in range(1, TT) if net[t] > 0)
ax.plot(cross, net[cross], "o", ms=9, color="#555", mec="white", mew=1.5, zorder=5)
ax.annotate(f"앞 토큰 {cross}개쯤: 손해가 도움보다 작아짐 → 0을 넘음", (cross, net[cross]), textcoords="offset points",
            xytext=(10, -26), fontsize=10.5, color="#333")
ax.legend(handles=ax.lines[1:4], labels=["① 앞 문맥이 주는 도움 (숏컷 있음)", "② 지금 토큰을 못 알아봐서 생긴 손해", "③ 숏컷 없음의 도움 (= ① − ②)"], fontsize=10, loc="lower right")
ax.set_xlim(-1, 61); ax.set_ylim(-0.85, 0.75)
ax.set_xlabel("앞 토큰 수")
ax.set_ylabel("도움 / 손해")
style(ax)
fig.suptitle("숏컷이 없으면: 앞 문맥의 도움 − 지금 토큰을 못 알아본 손해", fontsize=14, fontweight="bold")
fig.text(0.5, 0.905, "앞 문맥의 도움은 앞 토큰 몇 개만으로 생기지만, 손해가 줄어들 때까지 숏컷 없음은 0 아래에 머문다",
         ha="center", fontsize=10, color="#444")
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(HERE / "e5_2_fig_decomp.png", dpi=160)
print("decomp ok", cross)

# ---------------- 그림 4: 숏컷 없음 vs 있음 (지금 토큰 정보가 출력층까지 가는 길)
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def box(ax, x, y, w, h, text, fc, ec, sub=None, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2 + (0.09 if sub else 0), text, ha="center", va="center", fontsize=12,
            fontweight="bold" if bold else "normal", color="#222")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.13, sub, ha="center", va="center", fontsize=10.5, color="#444")


def arrow(ax, p, q, color="#555", lw=1.5, path=None):
    if path:
        xs_, ys_ = zip(*path)
        ax.plot(xs_[:-1] + (xs_[-1],), ys_, color=color, lw=lw)
        ax.annotate("", xy=path[-1], xytext=path[-2], arrowprops=dict(arrowstyle="-|>", color=color, lw=lw))
    else:
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw))


fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
for ax, res in zip(axs, (False, True)):
    ax.set_xlim(0, 4); ax.set_ylim(0, 3.4); ax.axis("off")
    box(ax, 0.4, 0.2, 1.0, 0.5, "좋 (앞 토큰)", "#eeeeee", "#999")
    box(ax, 2.0, 0.2, 1.0, 0.5, "ㅋ (지금 토큰)", "#d6f0e6", "#1D9E75")
    box(ax, 0.7, 1.3, 2.0, 0.55, "어텐션 (섞기)", "#e8e6fb", "#7F77DD", sub="ㅋ × 0.3 + 좋 × 0.7")
    box(ax, 0.7, 2.45, 2.0, 0.6, "출력층이 받는 것",
        "#f4f4f4", "#999", sub="ㅋ 그대로 + 섞은 것" if res else "섞은 것만")
    arrow(ax, (0.9, 0.72), (1.35, 1.28))
    arrow(ax, (2.5, 0.72), (2.05, 1.28))
    arrow(ax, (1.7, 1.87), (1.7, 2.43))
    if res:
        arrow(ax, None, None, color="#1D9E75", lw=3, path=[(3.02, 0.45), (3.35, 0.45), (3.35, 2.75), (2.72, 2.75)])
        ax.text(3.42, 1.6, "숏컷:\nㅋ를\n손대지 않고\n그대로", color="#0F6E56", fontsize=10.5, va="center")
        ax.set_title("숏컷 있음", fontsize=13, fontweight="bold")
    else:
        ax.set_title("숏컷 없음", fontsize=13, fontweight="bold")
fig.suptitle("숏컷은 지금 토큰을 그대로 넘기는 길이다 (앞 토큰은 어느 쪽이든 어텐션으로 온다)",
             fontsize=13.5, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(HERE / "e5_2_fig_shortcut.png", dpi=160)
print("shortcut ok")

# ---------------- 그림 5: 원인 (e5_2_cause_probe.json)
CP = HERE / "e5_2_cause_probe.json"
if CP.exists():
    C = json.loads(CP.read_text(encoding="utf-8"))["runs"]
    N = 41
    px = list(range(N))
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.9))
    for k, col, ls, name in (("none_s0", "#9e9e9e", "--", "숏컷 없음"), ("res_ln_s0", "#2a7ab9", "-", "숏컷 있음")):
        axs[0].plot(px, C[k]["self_w"][:N], color=col, ls=ls, lw=2.6, label=name)
        axs[1].plot(px, [100 * v for v in C[k]["probe"][:N]], color=col, ls=ls, lw=2.6, label=name)
    axs[0].set_ylabel("자기 자신에게 준 가중치 a_tt")
    axs[0].set_title("① 섞이는 정도는 두 모델이 같다", fontsize=12, fontweight="bold")
    axs[1].set_ylabel("h만 보고 지금 토큰을 맞힌 비율 (%)")
    axs[1].set_ylim(60, 102)
    axs[1].set_title("② 숏컷이 없으면 앞부분에서 지금 토큰이 h에서 지워진다", fontsize=12, fontweight="bold")
    axs[1].annotate("위치 0: 67%\n(3개 중 1개는 무슨 토큰인지 모름)", (0, 67), textcoords="offset points", xytext=(18, 2), fontsize=9.5)
    lossv = [mean_gain("res_ln", 0) - mean_gain("none", 0)] + [c - n for c, n in zip(
        smooth([mean_gain("res_ln", t) for t in range(128)], 2), smooth([mean_gain("none", t) for t in range(128)], 2))][1:N]
    miss = [100 * (1 - v) for v in C["none_s0"]["probe"][:N]]
    axs[2].plot(px, lossv, color="#c0392b", lw=2.6, label="손해 (예측 손실, 왼쪽 축)")
    t2 = axs[2].twinx()
    t2.plot(px, miss, color="#555", lw=2.2, ls=":", label="h에서 지워진 비율 % (오른쪽 축)")
    axs[2].set_ylabel("숏컷이 없어서 생긴 손해"); t2.set_ylabel("지금 토큰을 못 맞힌 비율 (%)")
    axs[2].set_title("③ 지워진 만큼 손해가 난다: 두 곡선이 함께 줄어든다", fontsize=12, fontweight="bold")
    h1, l1 = axs[2].get_legend_handles_labels(); h2, l2 = t2.get_legend_handles_labels()
    axs[2].legend(h1 + h2, l1 + l2, fontsize=9, loc="upper right")
    for side in ("top",):
        t2.spines[side].set_visible(False)
    for ax in axs:
        ax.set_xlabel("위치 (= 볼 수 있는 앞 토큰 수)")
        style(ax)
    axs[0].legend(fontsize=10); axs[1].legend(fontsize=10, loc="lower right")
    fig.suptitle("원인: 숏컷이 없으면 앞 토큰이 적은 위치에서 지금 토큰 정보가 실제로 지워진다", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.905, "h = 출력층 직전 벡터 · ②는 h에 선형 분류기를 붙여 지금 토큰을 맞힌 정확도 · ①② 시드 0, ③ 손해는 시드 3개 평균",
             ha="center", fontsize=10, color="#444")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(HERE / "e5_2_fig_cause.png", dpi=160)
    print("cause ok")
