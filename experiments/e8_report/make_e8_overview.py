# Day 8 결과 그림 2장. 값은 Kaggle 시드 3개(e8_final_light_seeds.json), Kaggle Ray Tune 출력(e8_assign_trials.csv),
# Colab 결과(e8_final_e7best_n24k.json), 맥 결과 파일에서 옮겨 적음
#   e8_overview.png       ① test 정확도: 무엇이 성능을 올렸나
#   e8_tune_overview.png  ② lr × dropout 9조합 ③ 최저 조합의 epoch별 loss
import pathlib, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name() if fs else "DejaVu Sans"
plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=15
HERE=pathlib.Path(__file__).resolve().parent
B="#257de0"; O="#f47230"; G="#9c9c9c"; T="#191919"; T2="#555555"
# ① test bars
fig,a=plt.subplots(figsize=(13,7.6))
names=["과제 설정\n384·8 · 마지막 블록만\n리뷰 4천","128·2 · 10만 자\n전체 학습\n리뷰 2만 4천","384·8 · 10만 자\n전체 학습\n리뷰 2만 4천","384·8 · 138만 자\n전체 학습\n리뷰 2만 4천"]
vals=[65.0,76.9,76.3,80.2]; cols=[G,B,B,O]
x=np.arange(4); a.bar(x,vals,width=0.62,color=cols)
for xi,v in zip(x,vals): a.text(xi,v-3.4,f"{v:.1f}",ha="center",fontsize=20,color="white",fontweight="bold")
a.errorbar([2,3],[76.28,80.23],yerr=[[76.28-75.88,80.23-79.91],[76.75-76.28,80.56-80.23]],fmt="none",ecolor=T,capsize=6,lw=1.5)
a.axhline(84.46,color=T,ls="--",lw=1.5); a.text(-0.45,85.1,"참고: TF-IDF 84.5 (글자 조각만 세는 분류기, 같은 리뷰)",fontsize=14,color=T)
a.annotate("",xy=(3,89.2),xytext=(2,89.2),arrowprops=dict(arrowstyle="<->",color=T,lw=1.5)); a.text(2.5,89.9,"글의 양만 바꿈: +3.9%p",ha="center",fontsize=15,fontweight="bold")
a.annotate("",xy=(2,81.2),xytext=(1,81.2),arrowprops=dict(arrowstyle="<->",color=T2,lw=1.2)); a.text(1.5,81.8,"모델만 22배: −0.6%p",ha="center",fontsize=14,color=T2)
a.set_xticks(x); a.set_xticklabels(names,fontsize=14); a.set_ylim(45,93); a.set_ylabel("test 정확도 (%), 리뷰 1만 개")
a.set_title("무엇이 분류 정확도를 올렸나? → 모델 크기가 아니라 사전 학습에서 읽은 글의 양",loc="left",fontsize=17,fontweight="bold")
a.grid(axis="y",alpha=.25)
for s in ("top","right"): a.spines[s].set_visible(False)
fig.text(0.01,-0.02,"검은 선 = 시드 3개의 범위(384·8 두 막대). 오른쪽 세 막대는 미세 튜닝 설정(전체 학습 · BCE · lr 1e-4 · 5 epoch)이 같고, 백본만 다르다",fontsize=12.5,color=T2)
fig.tight_layout(); fig.savefig(HERE/"e8_overview.png",dpi=150,bbox_inches="tight"); plt.close(fig)
# ② ③
fig,(b,c)=plt.subplots(1,2,figsize=(16,7),gridspec_kw=dict(width_ratios=[1,1.1],wspace=0.3))
lrs=["5e-5","1e-4","2e-4"]; drops=["0.1","0.2","0.3"]
L=np.array([[.4988,.5311,.5599],[.5206,.5469,.5610],[.5132,.4958,.5639]]); E_=np.array([[3,2,2],[2,2,2],[2,4,1]])
b.imshow(L,cmap="Blues_r",vmin=0.47,vmax=0.62)
for i in range(3):
    for j in range(3):
        tc="white" if L[i,j]<0.525 else T
        b.text(j,i-0.1,f"{L[i,j]:.3f}",ha="center",va="center",fontsize=20,fontweight="bold",color=tc)
        b.text(j,i+0.25,f"최저 {E_[i,j]} epoch",ha="center",va="center",fontsize=13,color=tc)
b.add_patch(plt.Rectangle((0.5,1.5),1,1,fill=False,ec=O,lw=3.5))
b.set_xticks(range(3)); b.set_xticklabels([f"dropout {d}" for d in drops]); b.set_yticks(range(3)); b.set_yticklabels([f"lr {l}" for l in lrs])
b.set_title("② lr · dropout을 바꾸면 val loss 바닥이 바뀌나?\n→ 9조합 모두 0.50~0.56",loc="left",fontsize=16,fontweight="bold")
ep=np.arange(1,7); tl=[.5057,.4360,.3998,.3382,.3039,.2519]; vl=[.5579,.5164,.5000,.4958,.5444,.5164]
c.plot(ep,tl,"-o",color=B,lw=2.5,ms=8); c.plot(ep,vl,"-o",color=O,lw=2.5,ms=8); c.fill_between(ep,tl,vl,color=O,alpha=.1)
c.axvline(4,color=T2,ls=":",lw=1.5); c.text(4.1,0.6,"val 최저 (4 epoch)",fontsize=14,color=T2)
c.text(6.12,tl[-1],"train",color=B,fontsize=15,va="center",fontweight="bold"); c.text(6.12,vl[-1],"val",color=O,fontsize=15,va="center",fontweight="bold")
c.set_xticks(ep); c.set_xlim(0.7,6.9); c.set_ylim(0.2,0.65); c.set_xlabel("epoch"); c.set_ylabel("loss"); c.grid(axis="y",alpha=.25)
for s in ("top","right"): c.spines[s].set_visible(False)
c.set_title("③ 최저 조합은 언제 외우기 시작하나?\n→ 4 epoch 뒤 val은 멈추고 train만 내려감",loc="left",fontsize=16,fontweight="bold")
fig.text(0.01,-0.03,"384 · 8 · 10만 자 백본, 과제 학습 루프(CE), Kaggle Ray Tune(ASHA)로 탐색. 주황 테두리 = val loss가 가장 낮은 조합(lr 2e-4 · dropout 0.2)",fontsize=12.5,color=T2)
fig.savefig(HERE/"e8_tune_overview.png",dpi=150,bbox_inches="tight"); print("ok")
