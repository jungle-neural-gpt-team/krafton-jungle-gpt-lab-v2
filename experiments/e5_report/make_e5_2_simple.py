"""e5_2 보고서용 쉬운 그림 2장: e5_2_fig_main.png, e5_2_fig_importance.png"""
import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"]
plt.rcParams["axes.unicode_minus"] = False
HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "e5_2_shortcut_gain.json").read_text(encoding="utf-8"))["runs"]
C = json.loads((HERE / "e5_2_cause_probe.json").read_text(encoding="utf-8"))["runs"]
NO, YES = "#9e9e9e", "#1D9E75"
NOTE = "손실 감소 = (방금 토큰만 보는 모델의 손실) − (앞 토큰까지 보는 모델의 손실),  손실 = −log(정답 토큰에 준 확률).  + 면 손실이 줄어듦"


def gain(a, t):
    return st.mean(R[f"base_s{s}"]["by_pos"][t] - R[f"{a}_s{s}"]["by_pos"][t] for s in (0, 1, 2))


def smooth(v, w=2):
    return [v[0]] + [st.mean(v[max(1, i - w): i + w + 1]) for i in range(1, len(v))]


def style(ax):
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


N = 41
x = list(range(N))
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.4))

# ① 지금 토큰을 알아본 비율
a.plot(x, smooth([100 * v for v in C["none_s0"]["probe"][:N]]), color=NO, lw=3, ls="--")
a.plot(x, [100 * v for v in C["res_ln_s0"]["probe"][:N]], color=YES, lw=3)
a.text(40, 101.2, "숏컷 있음: 항상 100%", color=YES, fontsize=11.5, fontweight="bold", ha="right")
a.text(5.5, 81, "숏컷 없음", color="#666", fontsize=11.5, fontweight="bold")
a.annotate("앞 토큰 0개: 67%\n(3번 중 1번은 지금 토큰이\n무엇인지 모름)", (0, 67), textcoords="offset points", xytext=(25, 0), fontsize=10.5,
           arrowprops=dict(arrowstyle="->", color="#666"))
a.annotate("앞 토큰 10개쯤:\n다시 알아봄", (10, 96), textcoords="offset points", xytext=(20, -55), fontsize=10.5,
           arrowprops=dict(arrowstyle="->", color="#666"))
a.set_ylim(60, 104); a.set_xlim(-1, 41)
a.set_xlabel("앞 토큰 수"); a.set_ylabel("지금 토큰을 알아본 비율 (%)")
a.set_title("① 숏컷이 없으면, 앞 토큰이 적을 때 지금 토큰을 못 알아본다", fontsize=12.5, fontweight="bold")
style(a)

# ② 앞 문맥의 도움
no = smooth([gain("none", t) for t in range(N)])
yes = smooth([gain("res_ln", t) for t in range(N)])
b.axhspan(-1, 0, color="#c0392b", alpha=0.06)
b.axhline(0, color="#333", lw=1)
b.plot(x, no, color=NO, lw=3, ls="--")
b.plot(x, yes, color=YES, lw=3)
b.text(40, yes[-1] + 0.05, "숏컷 있음: 처음부터 손실이 줄어듦", color=YES, fontsize=11.5, fontweight="bold", ha="right")
b.text(40, no[-1] - 0.12, "숏컷 없음", color="#666", fontsize=11.5, fontweight="bold", ha="right")
b.text(39, -0.75, "0 아래 = 손실이 오히려 늘어남\n(방금 토큰만 보는 것보다 못함)", color="#a33", fontsize=10.5, ha="right")
b.annotate("지금 토큰을 못 알아봐서 손실 증가", (0, no[0]), textcoords="offset points", xytext=(22, 10), fontsize=10.5,
           arrowprops=dict(arrowstyle="->", color="#666"))
cross = next(t for t in range(1, N) if no[t] > 0)
b.annotate(f"앞 토큰 {cross}개쯤:\n손실 증가 → 감소", (cross, no[cross]), textcoords="offset points", xytext=(18, -60), fontsize=10.5,
           arrowprops=dict(arrowstyle="->", color="#666"))
b.set_ylim(-0.85, 0.42); b.set_xlim(-1, 41)
b.set_xlabel("앞 토큰 수"); b.set_ylabel("손실 감소")
b.set_title("② 그래서 숏컷이 없으면, 앞 토큰이 쌓일 때까지 손실이 오히려 늘어난다", fontsize=12.5, fontweight="bold")
style(b)
fig.suptitle("숏컷은 지금 토큰을 출력층까지 그대로 전달한다", fontsize=15, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.subplots_adjust(bottom=fig.subplotpars.bottom + 0.06)
fig.text(0.5, 0.01, NOTE, ha="center", fontsize=14, fontweight="bold", color="#333")
fig.savefig(HERE / "e5_2_fig_main.png", dpi=160)

# 다음 토큰을 맞힐 때 각 정보가 줄여 준 손실
UNIGRAM = 6.25   # 학습 데이터의 토큰 빈도만 알 때의 검증 손실 (add-one, 학습 토큰 82,106개로 계산)
import math
base = st.mean(R[f"base_s{s}"]["mean"] for s in (0, 1, 2))
full = st.mean(R[f"res_ln_s{s}"]["mean"] for s in (0, 1, 2))
vals = [math.log(1000) - UNIGRAM, UNIGRAM - base, base - full]
names = ["자주 나오는 토큰을 아는 것", "지금 토큰", "앞 토큰들"]
cols = ["#bdbdbd", YES, "#7F77DD"]
fig, ax = plt.subplots(figsize=(9, 3.9))
bars = ax.barh(names[::-1], vals[::-1], color=cols[::-1], height=0.55)
for bar, v in zip(bars, vals[::-1]):
    ax.text(v + 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=12, fontweight="bold")
ax.set_xlim(0, 1.05)
ax.set_xlabel("다음 토큰을 맞힐 때 줄어든 손실 (검증 데이터 전체 평균)")
ax.set_title(f"평균적으로 지금 토큰이 앞 토큰들보다 손실을 약 {vals[1] / vals[2]:.0f}배 더 줄인다", fontsize=13, fontweight="bold")
style(ax)
fig.tight_layout()
fig.savefig(HERE / "e5_2_fig_importance.png", dpi=160)
print("ok", cross, [round(v, 2) for v in vals])

# ---------------- 쉬운 버전: 토큰 종류별
kinds = ["단어 첫 조각", "숫자", "공백", "단어 안 조각", "문장부호", "자모 (ㅋㅋ, ㅠㅠ)"]
show = {"단어 첫 조각": "다음 단어 (단어 첫 조각)", "숫자": "숫자", "공백": "공백 (단어 끝)",
        "단어 안 조각": "단어 안 조각 (인터 → 넷)", "문장부호": "문장부호", "자모 (ㅋㅋ, ㅠㅠ)": "자모 (ㅋㅋ, ㅠㅠ)"}
fig, ax = plt.subplots(figsize=(10, 5.4))
y = list(range(len(kinds)))
for off, k, col, name in ((-0.19, "none", NO, "숏컷 없음"), (0.19, "res_ln", YES, "숏컷 있음")):
    v = [st.mean(R[f"base_s{s}"]["by_kind"][kd]["loss"] - R[f"{k}_s{s}"]["by_kind"][kd]["loss"] for s in (0, 1, 2)) for kd in kinds]
    ax.barh([i + off for i in y], v, height=0.36, color=col, label=name)
    for i, val in enumerate(v):
        ax.text(val + (0.005 if val >= 0 else -0.005), i + off, f"{val:+.2f}", va="center",
                ha="left" if val >= 0 else "right", fontsize=10)
ax.axvline(0, color="#333", lw=1)
ax.set_yticks(y); ax.set_yticklabels([show[k] for k in kinds], fontsize=11); ax.invert_yaxis()
ax.set_xlim(-0.12, 0.38)
ax.set_xlabel("손실 감소 (+ 손실이 줄어듦 / − 손실이 늘어남)")
ax.legend(fontsize=11, loc="lower right")
ax.set_title("다음에 나올 토큰 종류별 손실 감소: 지금 토큰이 중요한 예측일수록 숏컷이 있을 때 더 크게 줄어든다",
             fontsize=12.5, fontweight="bold")
style(ax)
fig.tight_layout()
fig.subplots_adjust(bottom=fig.subplotpars.bottom + 0.06)
fig.text(0.5, 0.01, NOTE, ha="center", fontsize=14, fontweight="bold", color="#333")
fig.savefig(HERE / "e5_2_fig_token_kind.png", dpi=160)

# ---------------- 쉬운 버전: 위치별 (e5_2_fig_position.png 덮어씀)
ARCH = [("none", "어텐션만", "#9e9e9e", "--"), ("ln", "LN + 어텐션", "#e8833a", "--"),
        ("res", "숏컷 + 어텐션", "#59a14f", "-"), ("res_ln", "숏컷 + LN + 어텐션", YES, "-")]
fig, ax = plt.subplots(figsize=(11, 6))
ax.axhspan(-1, 0, color="#c0392b", alpha=0.06)
ax.axhline(0, color="#333", lw=1)
for k, name, col, ls in ARCH:
    v = smooth([gain(k, t) for t in range(N)])
    ax.plot(x, v, color=col, lw=2.8, ls=ls, label=name)
ax.text(40, -0.78, "0 아래 = 손실이 오히려 늘어남 (방금 토큰만 보는 것보다 못함)", color="#a33", fontsize=13, fontweight="bold", ha="right")
ax.annotate("숏컷 없음: 앞 토큰 0개에서 −0.77\n지금 토큰이 어텐션에 섞여 흐려지고\n메울 문맥도 없다", xy=(0.2, -0.75), xytext=(4, -0.62),
            fontsize=13, fontweight="bold", color="#333", arrowprops=dict(arrowstyle="->", color="#555", lw=1.5))
ax.annotate("앞 토큰 약 10개부터 0 위로:\n쌓인 문맥이 흐려진 만큼을 메운다", xy=(9.5, 0.0), xytext=(12, -0.33),
            fontsize=13, fontweight="bold", color="#333", arrowprops=dict(arrowstyle="->", color="#555", lw=1.5))
ax.annotate("숏컷 있음: 지금 토큰을 그대로 전해서\n거의 처음부터 0 위 (첫 위치만 −0.08)", xy=(2, 0.15), xytext=(6, 0.31),
            fontsize=13, fontweight="bold", color=YES, arrowprops=dict(arrowstyle="->", color=YES, lw=1.5))
ax.set_xlim(-1, 41); ax.set_ylim(-0.85, 0.45)
ax.set_xlabel("앞 토큰 수", fontsize=13, fontweight="bold"); ax.set_ylabel("손실 감소", fontsize=15, fontweight="bold")
ax.legend(fontsize=13, prop={"weight":"bold","size":13}, loc="lower right", bbox_to_anchor=(1, 0.1))
ax.set_title("LN을 넣어도 손실 증가는 그대로, 숏컷을 넣어야 손실이 감소한다", fontsize=15, fontweight="bold")
style(ax)
fig.tight_layout()
fig.subplots_adjust(bottom=fig.subplotpars.bottom + 0.06)
fig.text(0.5, 0.01, NOTE, ha="center", fontsize=14, fontweight="bold", color="#333")
fig.savefig(HERE / "e5_2_fig_position.png", dpi=160)
print("simple kind/position ok")
