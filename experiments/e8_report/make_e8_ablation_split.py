# 끄기 실험을 "단어를 이어 가는 조각"(74%)과 "새 단어의 첫 조각"(26%)으로 나눠 그린다 (138만 자 최종 백본)
import json, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in glob.glob("/usr/share/fonts/**/*.tt[fc]",recursive=True)+glob.glob("/System/Library/Fonts/**/*",recursive=True) if any(k in f for k in ["NotoSansCJK","AppleSDGothic","Nanum"])]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
plt.rcParams["font.size"]=14
r=json.load(open("e8_ablation_split.json"))
G=[("이어 가는 조각 (74%)","#2a6fdb"),("새 단어 첫 조각 (26%)","#e8871e")]
C=["어텐션 끔","FFN 끔","둘 다 끔"]
fig,ax=plt.subplots(figsize=(12,5.2))
y=np.arange(3); h=0.36
for gi,(g,c) in enumerate(G):
    key=g.split(" (")[0]; base=r["전체"][key]
    d=[r[k][key]-base for k in C]
    ax.barh(y+(gi-0.5)*h,d,h,color=c,label=f"{g}: 기준 손실 {base:.2f}")
    for yy,v in zip(y,d): ax.text(v+0.04,yy+(gi-0.5)*h,f"+{v:.2f}",va="center",fontsize=14,fontweight="bold")
ax.set_yticks(y); ax.set_yticklabels(C); ax.invert_yaxis(); ax.set_xlim(0,3.9)
ax.set_xlabel("다음 토큰 손실이 얼마나 늘었나",fontsize=14)
ax.grid(axis="x",alpha=.3); [ax.spines[s].set_visible(False) for s in ("top","right")]
ax.legend(loc="upper right",fontsize=12.5)
fig.canvas.draw(); t=ax.get_yticklabels()[0]; t.set_color("#d62728"); t.set_fontweight("bold"); t.set_bbox(dict(boxstyle="round,pad=0.35",fc="none",ec="#d62728",lw=2.5))
sh=[(r["어텐션 끔"][k]-r["전체"][k])/(r["둘 다 끔"][k]-r["전체"][k])*100 for k in ("이어 가는 조각","새 단어 첫 조각")]
ax.set_title(f"새 단어의 첫 조각에서는 어텐션의 몫이 더 크다\n둘 다 끈 손실 증가 중 어텐션만 끈 몫: 이어 가는 조각 {sh[0]:.0f}% → 새 단어 첫 조각 {sh[1]:.0f}%",loc="left",fontsize=15,fontweight="bold")
fig.text(0.01,-0.03,"138만 자 사전 학습 모델, 검증 글 약 6.6만 토큰. 끔 = 시험할 때만 그 부품을 막음(어텐션: 자기 자신만 보게, FFN: 출력 0).",fontsize=12,color="#555")
fig.tight_layout(); fig.savefig("e8_ablation_split.png",dpi=150,bbox_inches="tight"); print("ok")
