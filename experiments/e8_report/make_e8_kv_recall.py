import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import glob
fs=[f for f in glob.glob("/usr/share/fonts/**/*.[ot]t[fc]",recursive=True)+glob.glob("/Library/Fonts/*")+glob.glob("/System/Library/Fonts/**/*",recursive=True) if any(k in f for k in ["Nanum","AppleSDGothic","NotoSansCJK","NotoSansKR"])]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=13
# Kaggle 결과 (kv_recall_kaggle.py, test 2,000개)
R={(8,"ffn_only"):[3.2,2.6,3.5],(8,"attn_noshort"):[14.5,98.5,100],(8,"transformer"):[16.4,100,100],(8,"gru"):[12.0,17.6,17.5],
   (32,"ffn_only"):[3.2,3.3,3.2],(32,"attn_noshort"):[3.9,5.9,8.4],(32,"transformer"):[4.8,6.0,100],(32,"gru"):[3.3,3.7,9.3]}
ATT={8:{"attn_noshort":54,"transformer":98},32:{"attn_noshort":5,"transformer":100}}
json.dump({f"{k[0]}_{k[1]}":v for k,v in R.items()},open("e8_kv_recall.json","w"),ensure_ascii=False,indent=1)
N=[1000,10000,100000]
S=[("ffn_only","FFN만 (어텐션 없음)","#2a78b5"),("attn_noshort","어텐션+FFN, 숏컷 없음","#e8871e"),("transformer","트랜스포머 블록 (숏컷 있음)","#2ca02c"),("gru","GRU (RNN)","#d62728")]
fig,ax=plt.subplots(1,2,figsize=(13,5.2),sharey=True)
for a,p,L in zip(ax,[8,32],[18,66]):
    for k,lab,c in S:
        a.plot(N,R[(p,k)],"-o",color=c,lw=2.5,ms=8,label=lab)
    a.axhline(100/32,ls="--",color="#888",lw=1.5,label="찍기 (3.1%)")
    a.set_xscale("log"); a.set_xticks(N); a.set_xticklabels(["1천","1만","10만"])
    a.set_title(f"쌍 {p}개 (시퀀스 {L}토큰)",fontsize=15,fontweight="bold")
    a.set_xlabel("학습 시퀀스 수",fontsize=13,fontweight="bold"); a.grid(alpha=.3); a.set_ylim(-3,105)
    t=ATT[p]; a.text(9e4 if p==8 else 1.1e3,45 if p==8 else 92,f"정답 칸을 보는 비율 (10만)\n숏컷 있음 {t['transformer']}%\n숏컷 없음 {t['attn_noshort']}%",ha="right" if p==8 else "left",va="center" if p==8 else "top",fontsize=12,fontweight="bold",bbox=dict(fc="white",ec="#bbb"))
ax[0].set_ylabel("test 정답률 (%)",fontsize=13,fontweight="bold")
ax[1].legend(loc="center left",bbox_to_anchor=(0.0,0.45),fontsize=11.5,framealpha=.95)
fig.suptitle("키-값 찾기: 답이 지금 토큰에 없고, 위치도 매번 다를 때",fontsize=16,fontweight="bold")
fig.tight_layout(); fig.savefig("e8_kv_recall.png",dpi=150,bbox_inches="tight"); print(fs[:1])
