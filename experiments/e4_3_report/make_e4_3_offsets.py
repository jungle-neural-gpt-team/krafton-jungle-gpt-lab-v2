# e4_3_offset_table.json(이미 있는 결과)으로, 헤드가 몇 칸 앞을 얼마나 보는지 그린다. 새 학습 없음.
import json, pathlib, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=14
H=pathlib.Path(__file__).resolve().parent
d=json.load(open(H/"e4_3_offset_table.json")); off=d["offsets"]; W=np.array(d["weights"])/d["uniform"]
lab={0:"자기 자신",1:"바로 왼쪽",2:"두 칸 왼쪽",13:"윗줄 오른쪽\n(13칸 앞)",14:"바로 위\n(14칸 앞)",15:"윗줄 왼쪽\n(15칸 앞)",28:"두 줄 위 바로 위\n(28칸 앞)"}
fig,ax=plt.subplots(figsize=(12,5.2)); x=np.arange(len(off))
for h in range(W.shape[0]): ax.plot(x,W[h],"o",color="#9aa0a6",alpha=.6,ms=6,label="헤드 하나" if h==0 else None)
ax.bar(x,W.mean(0),width=.55,color=["#9aa0a6"]*3+["#2a6fdb"]*3+["#e8710a"],alpha=.85,label="헤드 8개 평균")
for xi,v in zip(x,W.mean(0)): ax.text(xi,v+.12,f"{v:.1f}배",ha="center",fontsize=13,fontweight="bold")
ax.axhline(1,ls="--",color="#555",lw=1.2,label="고르게 볼 때 (1배)")
ax.set_xticks(x); ax.set_xticklabels([lab[o] for o in off],fontsize=12); ax.set_ylabel("어텐션 가중치 (고르게 볼 때의 몇 배)")
ax.set_title("숫자 그림을 한 줄로 편 196칸에서, 헤드는 바로 윗줄을 3배 · 두 줄 위도 1.5배 더 봤다",fontsize=15,loc="left")
ax.legend(fontsize=11,loc="upper left"); ax.grid(axis="y",alpha=.3); ax.set_ylim(0,max(W.max(),W.mean(0).max())+0.8)
fig.tight_layout(); fig.savefig(H/"e4_3_fig5_offsets.png",dpi=140)
