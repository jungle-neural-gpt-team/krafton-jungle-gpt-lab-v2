# 어텐션은 "바로 앞"이 아니라 "답이 있는 칸"을 보나: 리뷰(138만 자, 블록 1) vs 합성(답이 늘 d칸 앞)
import json, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in glob.glob("/usr/share/fonts/**/*.tt[fc]",recursive=True)+glob.glob("/System/Library/Fonts/**/*",recursive=True) if any(k in f for k in ["NotoSansCJK","AppleSDGothic","Nanum"])]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=13
rev=np.array(json.load(open("e8_distance_profile.json"))["138만"])[0][:21]   # 블록 1, 헤드 평균
syn=json.load(open("e8_dback.json"))
x=np.arange(21)
fig,ax=plt.subplots(1,2,figsize=(13,4.8),sharey=True)
ax[0].bar(x,rev*100,color="#2a78b5",width=.75)
ax[0].text(1.4,rev[1]*100,f" {rev[1]*100:.0f}%",va="center",fontsize=13,fontweight="bold")
ax[0].set_title("① 리뷰 글 (138만 자 모델, 블록 1)\n단서가 바로 앞에 있어서 바로 앞을 본다",loc="left",fontsize=14,fontweight="bold")
cols={1:"#e8871e",4:"#2ca02c",16:"#d62728"}
for d,c in cols.items():
    p=np.array(syn[f"d{d}_n300"]["prof"])[1]          # 블록 2, (헤드, 거리)
    h=int(p[:,d].argmax()); ax[1].plot(x,p[h]*100,"-o",color=c,lw=2.5,ms=6,label=f"답이 {d}칸 앞")
    ax[1].text(d,p[h,d]*100+3,f"{p[h,d]*100:.0f}%",ha="center",fontsize=13,fontweight="bold",color=c)
ax[1].set_title("② 합성 데이터: 답이 늘 d칸 앞에 있으면\n그 칸을 정확히 본다",loc="left",fontsize=14,fontweight="bold")
ax[1].legend(loc="center right",fontsize=12)
for a in ax[:2]:
    a.set_xticks([0,1,4,8,12,16,20]); a.set_xlabel("몇 칸 앞을 보나 (0 = 자기 자신)",fontsize=13,fontweight="bold"); a.grid(alpha=.3,axis="y"); a.set_ylim(0,105)
ax[0].set_ylabel("어텐션 비율 (%)",fontsize=13,fontweight="bold")
fig.text(0.01,-0.03,"①은 헤드 4개 평균. ②는 블록 2에서 그 칸을 가장 많이 본 헤드, 정답률은 세 경우 모두 100%.",fontsize=12,color="#555")
fig.tight_layout(); fig.savefig("e8_dback.png",dpi=150,bbox_inches="tight"); print("ok")
