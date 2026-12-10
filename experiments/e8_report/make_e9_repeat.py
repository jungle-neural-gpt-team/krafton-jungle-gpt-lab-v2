# 같은 리뷰를 두 번 이어 붙였을 때 두 번째 리뷰를 더 잘 맞히나 (138만 자 모델, 리뷰 600개)
import glob, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in glob.glob("/usr/share/fonts/**/*.tt[fc]",recursive=True)+glob.glob("/System/Library/Fonts/**/*",recursive=True) if any(k in f for k in ["NotoSansCJK","AppleSDGothic","Nanum"])]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
plt.rcParams["font.size"]=14
d=json.load(open("e9_repeat.json"))
G=["전체","어텐션 끔"]; L=["모델 그대로","어텐션 끔"]
a=[d[g]["첫 번째 리뷰"] for g in G]; b=[d[g]["두 번째 리뷰(같은 글)"] for g in G]
fig,ax=plt.subplots(figsize=(10,4.8)); x=np.arange(2); w=0.36
ax.bar(x-w/2-0.01,a,w,color="#9aa0a6",label="첫 번째 리뷰")
ax.bar(x+w/2+0.01,b,w,color="#2a6fdb",label="두 번째 리뷰 (같은 글이 약 40칸 앞에 있음)")
for xx,v in list(zip(x-w/2,a))+list(zip(x+w/2,b)): ax.text(xx,v+0.08,f"{v:.2f}",ha="center",fontsize=14,fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(L); ax.set_ylim(0,6.2); ax.set_ylabel("손실 (낮을수록 잘 맞힘)")
ax.legend(loc="upper left",fontsize=12,frameon=False); [ax.spines[s].set_visible(False) for s in ("top","right")]; ax.grid(axis="y",alpha=.3)
ax.set_title("같은 리뷰를 한 번 더 읽어도 손실은 3.60 → 3.50으로 거의 그대로였다",loc="left",fontsize=15,fontweight="bold")
fig.text(0.01,-0.07,"입력: 리뷰 + 줄바꿈 + 같은 리뷰 (리뷰 20~60토큰, 600개). 138만 자로 사전 학습한 최종 모델, 시험만 함.\n합성 데이터(16칸 앞 토큰 맞히기)에서는 같은 상황에서 손실이 0까지 내려갔다.",fontsize=11.5,color="#555")
fig.tight_layout(); fig.savefig("e9_repeat.png",dpi=150,bbox_inches="tight"); print("ok")
