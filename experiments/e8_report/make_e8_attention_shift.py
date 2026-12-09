# 글을 더 읽히면 어텐션이 보는 곳이 달라지나: 학습 전 · 10만 자 · 138만 자 · 분류기의 블록별 어텐션 통계
# 입력: attn_stats4.json (검증 글 128토큰 조각 40개, 리뷰 경계 = 줄바꿈, 헤드 4개 평균)
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name(); plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=13
d=json.load(open(sys.argv[1] if len(sys.argv)>1 else "experiments/e8_report/e8_attention_shift.json"))
S=[("untrained","학습 전","#bdbdbd","-"),("pre10","사전 학습 10만 자","#9aa0a6","-"),("pre138","사전 학습 138만 자","#2a6fdb","-"),("cls138","미세 튜닝 후 분류기","#e8710a","--")]
P=[("inrev","지금 리뷰 안을 보는 비율","높을수록 앞 리뷰를 무시",(0.4,0.9)),("dist","평균 몇 토큰 앞을 보나","낮을수록 가까운 곳",(0,36)),("prev","바로 앞 토큰에 주는 비율","",(0,0.65))]
fig,axs=plt.subplots(1,3,figsize=(17,5)); L=np.arange(1,9)
for ax,(k,t,sub,yl) in zip(axs,P):
    for key,lab,col,ls in S:
        v=[np.mean(b[k]) for b in d[key]]
        ax.plot(L,v,ls,marker="o",color=col,lw=2.6 if key=="pre138" else 2,label=lab)
    ax.set_title(t+(f"\n({sub})" if sub else "\n "),fontsize=14); ax.set_xlabel("블록"); ax.set_xticks(L); ax.set_ylim(*yl); ax.grid(alpha=.3)
axs[0].legend(loc="upper left",fontsize=11.5)
fig.suptitle("글을 더 읽히면 어텐션이 보는 곳이 달라지나? → 10만 자에서는 학습 전과 거의 같고, 138만 자에서야 지금 리뷰의 가까운 곳을 본다",fontsize=15,fontweight="bold",x=0.01,ha="left")
fig.text(0.01,-0.03,"모두 384 · 8 같은 구조. 검증 글 128토큰 조각 40개(여러 리뷰가 줄바꿈으로 이어짐), 헤드 4개 평균. 학습 전은 같은 시드의 무작위 가중치. 같은 측정을 팀원 PR #30이 Basic 모델에 했다",fontsize=11,color="#555")
fig.tight_layout(rect=(0,0,1,0.93)); fig.savefig("experiments/e8_report/e8_attention_shift.png",dpi=140,bbox_inches="tight"); print("ok")
