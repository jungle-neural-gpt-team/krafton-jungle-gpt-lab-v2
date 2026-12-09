# 최종 가중치에서 어텐션 / FFN을 끄면 얼마나 나빠지나 (e8_ablation*.json). 새 학습 없음
import json, sys, pathlib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=14
H=pathlib.Path(__file__).resolve().parent
src=sys.argv[1] if len(sys.argv)>1 else "e8_ablation_local.json"
lab_lm=sys.argv[2] if len(sys.argv)>2 else "384 · 8 백본 (사전 학습 10만 자)"
lab_cl=sys.argv[3] if len(sys.argv)>3 else "128 · 2 분류기 (76.9%)"
d=json.load(open(H/src)); names=["전체","어텐션 끔","FFN 끔","둘 다 끔"]; cols=["#5f6368","#2a6fdb","#e8710a","#9aa0a6"]
fig,(a,b)=plt.subplots(1,2,figsize=(16,5.8))
v=[d["lm_val_loss"][n] for n in names]; a.bar(names,v,color=cols,width=.6)
for i,x in enumerate(v): a.text(i,x+.05,f"{x:.2f}"+("" if i==0 else f"\n(+{x-v[0]:.2f})"),ha="center",fontsize=13)
a.set_ylim(4,7.4); a.set_ylabel("다음 토큰 val loss (낮을수록 좋음)")
a.set_title(f"① 사전 학습: FFN을 끄면 가장 크게 무너진다\n    {lab_lm}",loc="left",fontsize=14,fontweight="bold")
v=[100*d["cls_test_acc"][n] for n in names]; b.bar(names,v,color=cols,width=.6)
for i,x in enumerate(v): b.text(i,x+1,f"{x:.1f}%"+("" if i==0 else f"\n({x-v[0]:+.1f}%p)"),ha="center",fontsize=13)
b.axhline(50,ls="--",color="#555",lw=1.2); b.text(3.45,51,"찍기 50%",ha="right",fontsize=11,color="#555")
b.set_ylim(40,92); b.set_ylabel("감성 분류 test 정확도 (%)")
b.set_title(f"② 분류: 어텐션을 끄면 찍기에 가깝게 떨어진다\n    {lab_cl}",loc="left",fontsize=14,fontweight="bold")
for ax in (a,b): ax.grid(axis="y",alpha=.3)
fig.suptitle("학습된 가중치에서 부품 하나를 끄면 · 어텐션 끔 = 자기 자신만 보게 mask, FFN 끔 = FFN 출력을 0으로",fontsize=15)
fig.text(0.5,0.01,"학습 때 본 적 없는 상태로 바꾼 것이라 \"그 부품에 얼마나 의존하나\"로 읽는다. 검증 글 2만 자 · test 리뷰 1만 개",ha="center",fontsize=11.5,color="#555")
fig.tight_layout(rect=[0,0.04,1,0.92]); fig.savefig(H/"e8_ablation.png",dpi=140)
