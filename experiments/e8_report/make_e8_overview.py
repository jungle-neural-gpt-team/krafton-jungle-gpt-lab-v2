# 값은 Kaggle Ray Tune 출력(e8_assign_trials.csv), Colab 결과(e8_final_e7best_n24k.json), 맥 결과 파일에서 옮겨 적음
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams["font.family"]=["AppleGothic","Noto Sans CJK KR","Noto Sans CJK JP"]; plt.rcParams["axes.unicode_minus"]=False
B="#257de0"; O="#f47230"; G="#9c9c9c"; LG="#d9d9d9"; T="#191919"; T2="#666666"
fig=plt.figure(figsize=(19,6.6)); gs=fig.add_gridspec(1,3,width_ratios=[1.45,1,1.05],wspace=0.32)
# ① test bars
a=fig.add_subplot(gs[0])
names=["과제 설정\n384·8 · 마지막 블록만\n리뷰 4천","128·2\n10만 자\n리뷰 2만 4천","384·8\n10만 자\nBCE · 클리핑","384·8\n138만 자 (파일 전부)\nBCE · 클리핑"]
vals=[65.0,76.85,76.75,80.23]; cols=[G,B,B,O]
x=np.arange(len(vals)); bars=a.bar(x,vals,width=0.62,color=cols)
for xi,v in zip(x,vals): a.text(xi,v-2.6,f"{v:.1f}",ha="center",fontsize=12,color="white",fontweight="bold")
a.errorbar([3],[80.23],yerr=[[80.23-79.91],[80.56-80.23]],fmt="none",ecolor=T,capsize=5,lw=1.2)
a.axhline(81.05,color=T,ls="--",lw=1.2); a.text(-0.45,81.5,"TF-IDF 대조군 81.1 (사전 학습 없음, 리뷰 6천)",fontsize=10.5,color=T)
a.set_xticks(x); a.set_xticklabels(names,fontsize=10.5)
a.set_xlabel("모두 Light 설정(vocab 1,000 · 배치 8). 10만 자 / 138만 자 = 사전 학습 파일에서 읽은 범위 (138만 자도 Basic 아님)\n오른쪽 두 막대는 미세 튜닝 설정(전체 학습 · BCE · 클리핑 · lr 1e-4 · 리뷰 2만 4천)이 같다",fontsize=10,color=T2,labelpad=8); a.set_ylim(45,87); a.set_ylabel("test 정확도 (%) · 리뷰 1만 개",color=T2)
a.set_title("① 사전 학습에서 읽는 범위를 10만 → 138만 자로 늘리자\n    76.8 → 80.2, TF-IDF(81.1)에 0.9%p까지",fontsize=12,fontweight="bold",loc="left",color=T)
a.annotate("",xy=(3,83.3),xytext=(2,83.3),arrowprops=dict(arrowstyle="<->",color=T2)); a.text(2.45,83.8,"읽는 범위만 10만 → 138만 자: +3.5%p",ha="center",fontsize=10,color=T2)
# ② heatmap best val loss
b=fig.add_subplot(gs[1])
lrs=["5e-5","1e-4","2e-4"]; drops=["0.1","0.2","0.3"]
L=np.array([[.4988,.5311,.5599],[.5206,.5469,.5610],[.5132,.4958,.5639]])
E_=np.array([[3,2,2],[2,2,2],[2,4,1]]); R=np.array([[5,2,2],[2,2,2],[4,6,2]])
im=b.imshow(L,cmap="Blues_r",vmin=0.47,vmax=0.62)
for i in range(3):
    for j in range(3):
        cut = R[i,j]==2
        tc = "white" if L[i,j] < 0.525 else T
        b.text(j,i-0.12,f"{L[i,j]:.3f}",ha="center",va="center",fontsize=14,fontweight="bold",color=tc)
        b.text(j,i+0.22,f"최저 {E_[i,j]} epoch"+("\n(2 epoch에서 중단)" if cut else ""),ha="center",va="center",fontsize=10,color=tc)
b.add_patch(plt.Rectangle((0.5,1.5),1,1,fill=False,ec=O,lw=3))
b.set_xticks(range(3)); b.set_xticklabels([f"dropout {d}" for d in drops],fontsize=11); b.set_yticks(range(3)); b.set_yticklabels([f"lr {l}" for l in lrs],fontsize=11)
b.set_title("② lr · dropout 9개 조합의 최저 val loss:\n    모두 0.50~0.56, 바닥 높이는 거의 같다",fontsize=12,fontweight="bold",loc="left",color=T)
b.set_xlabel("Kaggle에서 과제 학습 루프(CE 손실)로 탐색 · 주황 테두리 = val loss가 가장 낮은 조합",color=T2,fontsize=10.5)
# ③ best curve
c=fig.add_subplot(gs[2]); ep=np.arange(1,7)
tl=[.5057,.4360,.3998,.3382,.3039,.2519]; vl=[.5579,.5164,.5000,.4958,.5444,.5164]
c.plot(ep,tl,"-o",color=B,lw=2,ms=6); c.plot(ep,vl,"-o",color=O,lw=2,ms=6)
c.fill_between(ep,tl,vl,color=O,alpha=.1)
c.axvline(4,color=T2,ls=":",lw=1.2); c.text(4.08,0.585,"조기 종료 기준점\n(val loss 최저, 4 epoch)",fontsize=10.5,color=T2)
c.text(6.1,tl[-1],"train",color=B,fontsize=10.5,va="center",fontweight="bold"); c.text(6.1,vl[-1],"val",color=O,fontsize=10.5,va="center",fontweight="bold")
c.annotate("간격 0.05",(1,.53),fontsize=10.5,color=T2,ha="center",xytext=(1.3,0.60))
c.annotate("간격 0.26",(6,.385),fontsize=10.5,color=T2,ha="center",xytext=(5.6,0.40))
c.set_xticks(ep); c.set_xlim(0.7,6.7); c.set_ylim(0.2,0.65); c.set_xlabel("epoch",color=T2); c.set_ylabel("loss",color=T2)
c.set_title("③ 최적 조합(lr 2e-4 · dropout 0.2): train은 계속\n    내려가고 val은 4 epoch 뒤 멈춘다",fontsize=12,fontweight="bold",loc="left",color=T)
for ax in (a,c):
    ax.grid(axis="y",alpha=.25)
    for s in ("top","right"): ax.spines[s].set_visible(False)
fig.suptitle("Day 8 감성 분류 미세 튜닝",fontsize=16,fontweight="bold",color=T,x=0.5)
fig.text(0.5,0.905,"vocab 1,000 (Light) · 미세 튜닝 데이터: NSMC 리뷰 2만 4천 / val 6천 / test 1만 (긍정 비율 약 0.5) · ②③은 384·8 Light 백본(10만 자)",ha="center",fontsize=10.5,color=T2)
fig.subplots_adjust(top=0.80,bottom=0.25,left=0.04,right=0.98)
import pathlib; fig.savefig(pathlib.Path(__file__).resolve().parent / "e8_overview.png",dpi=160)
