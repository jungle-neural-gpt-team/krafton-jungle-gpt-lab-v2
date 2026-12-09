# 값은 Kaggle Ray Tune 출력(e8_assign_trials.csv), Colab 결과(e8_final_e7best_n24k.json), 맥 결과 파일에서 옮겨 적음
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"]=["AppleGothic","Noto Sans CJK KR","Noto Sans CJK JP"]; plt.rcParams["axes.unicode_minus"]=False
ep=[1,2,3,4,5,6]
K=dict(tl=[.5057,.4360,.3998,.3382,.3039,.2519], vl=[.5579,.5164,.5000,.4958,.5444,.5164],
       ta=[.7480,.7944,.8127,.8493,.8694,.8976], va=[.7087,.7482,.7567,.7618,.7578,.7692])
C=dict(vl=[.4377,.4326,.4923,.5692,.6660,.8481], va=[.7912,.8068,.8057,.8112,.8132,.8047])
B="#257de0"; O="#f47230"; T="#191919"; T2="#666666"
fig,(a,b)=plt.subplots(1,2,figsize=(14,5.4))
# loss
a.plot(ep,C["vl"],"-o",color=O,lw=2,ms=7,label="① 클리핑 1.0 · BCE · lr 1e-4 · dropout 0.1 (Colab) — val")
a.plot(ep,K["vl"],"-o",color=B,lw=2,ms=7,label="② 과제 루프 · CE · 클리핑 없음 · lr 2e-4 · dropout 0.2 (Kaggle) — val")
a.plot(ep,K["tl"],"--o",color=B,lw=1.5,ms=5,alpha=.6,label="② train")
a.scatter([2],[C["vl"][1]],s=220,facecolors="none",edgecolors=O,lw=2,zorder=4)
a.scatter([4],[K["vl"][3]],s=220,facecolors="none",edgecolors=B,lw=2,zorder=4)
a.annotate("① val loss 최저\n0.433 (2 epoch)",(2,C["vl"][1]),xytext=(2.15,0.24),fontsize=9.5,color=T,arrowprops=dict(arrowstyle="-",color=T2))
a.annotate("② val loss 최저\n0.496 (4 epoch)",(4,K["vl"][3]),xytext=(4.25,0.40),fontsize=9.5,color=T,arrowprops=dict(arrowstyle="-",color=T2))
a.set_title("① val loss: ①은 더 낮게 시작하지만 2 epoch 뒤 급하게 오른다",fontsize=12,fontweight="bold",color=T,loc="left")
a.set_ylabel("loss (교차 엔트로피, 낮을수록 좋음)",color=T2); a.set_ylim(0.2,0.9)
# acc
b.plot(ep,[x*100 for x in C["va"]],"-o",color=O,lw=2,ms=7,label="① val")
b.plot(ep,[x*100 for x in K["va"]],"-o",color=B,lw=2,ms=7,label="② val")
b.plot(ep,[x*100 for x in K["ta"]],"--o",color=B,lw=1.5,ms=5,alpha=.6,label="② train")
b.scatter([5],[C["va"][4]*100],s=220,facecolors="none",edgecolors=O,lw=2,zorder=4)
b.scatter([4],[K["va"][3]*100],s=220,facecolors="none",edgecolors=B,lw=2,zorder=4)
b.annotate("① 고른 지점 (val 정확도 최고, 5 epoch)\n→ test 80.2% (시드 3개, 79.9~80.6)",(5,C["va"][4]*100),xytext=(2.0,88.3),fontsize=9.5,color=T,arrowprops=dict(arrowstyle="-",color=T2))
b.annotate("② 고른 지점 (val loss 최저, 4 epoch)\nval 76.2%",(4,K["va"][3]*100),xytext=(4.1,72.0),fontsize=9.5,color=T,arrowprops=dict(arrowstyle="-",color=T2))
b.axhline(81.1,color=T2,lw=1,ls=":"); b.text(1.0,81.35,"TF-IDF 대조군 test 81.1%",fontsize=9,color=T2)
b.set_title("② val 정확도: ①이 매 epoch 4~5%p 높다",fontsize=12,fontweight="bold",color=T,loc="left")
b.set_ylabel("정확도 (%)",color=T2); b.set_ylim(68,92)
for ax in (a,b):
    ax.set_xlabel("epoch",color=T2); ax.set_xticks(ep); ax.grid(alpha=.25)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=T2)
a.legend(frameon=False,fontsize=8.5,loc="upper left")
b.legend(frameon=False,fontsize=9,loc="lower right")
fig.suptitle("미세 튜닝 학습 곡선: 두 설정 비교 (백본 차원 384 · 블록 8, 전체 학습, 리뷰 2만 4천 / val 6천, 배치 64)",fontsize=13,fontweight="bold",color=T)
fig.text(0.5,0.905,"①은 val loss가 2 epoch 이후 크게 오르는데(과대적합) 정확도는 계속 높다 · 동그라미 = 각 실행이 최종으로 고른 epoch · ①의 train 값은 기록 없음",ha="center",fontsize=10,color=T2)
fig.tight_layout(rect=(0,0,1,0.9)); import pathlib; fig.savefig(pathlib.Path(__file__).resolve().parent / "e8_curve_compare.png",dpi=160)
