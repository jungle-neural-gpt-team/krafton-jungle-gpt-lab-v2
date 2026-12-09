# 합성 데이터(답이 늘 d칸 앞)에서 어텐션/FFN 끄기: 정답률이 얼마나 떨어지나 (조건 ① 그림과 같은 모양)
import json, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in glob.glob("/usr/share/fonts/**/*.tt[fc]",recursive=True)+glob.glob("/System/Library/Fonts/**/*",recursive=True) if any(k in f for k in ["NotoSansCJK","AppleSDGothic","Nanum"])]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
plt.rcParams["font.size"]=15
r=json.load(open("e8_dback_ablation.json")); C=["어텐션 끔","FFN 끔","둘 다 끔"]; col=["#2a6fdb","#e8710a","#9aa0a6"]
ks=["d4","d16"]
fig,axs=plt.subplots(1,len(ks),figsize=(8.5*len(ks),5.2))
for ax,k in zip(np.atleast_1d(axs),ks):
    d=[(r[k][c]-r[k]["전체"])*100 for c in C]
    ax.barh(C,d,color=col,height=.6); ax.invert_yaxis(); ax.axvline(0,color="#333",lw=1)
    for i,x in enumerate(d): ax.text(x-1.5,i,f"{x:.1f}%p",va="center",ha="right",fontsize=16,fontweight="bold")
    ax.set_xlim(-110,2); ax.set_xlabel("정답률이 얼마나 떨어졌나 (기준 100%, 찍기 6.3%)")
    ax.set_title(f"답이 늘 {k[1:]}칸 앞: 어텐션을 끄면 찍기 수준",loc="left",fontsize=16,fontweight="bold")
    ax.grid(axis="x",alpha=.3); [ax.spines[s].set_visible(False) for s in ("top","right")]
    fig.canvas.draw(); t=ax.get_yticklabels()[0]; t.set_color("#d62728"); t.set_fontweight("bold"); t.set_bbox(dict(boxstyle="round,pad=0.35",fc="none",ec="#d62728",lw=2.5))
fig.text(0.01,-0.04,"합성 데이터(무작위 글자 16종), 같은 GPT 코드(차원 64, 블록 2). 끔 = 다 학습된 모델에서 시험할 때만 그 부품을 막음(어텐션: 자기 자신만 보게, FFN: 출력 0).",fontsize=12.5,color="#555")
fig.tight_layout(); fig.savefig("e8_dback_ablation.png",dpi=150,bbox_inches="tight"); print("ok")
