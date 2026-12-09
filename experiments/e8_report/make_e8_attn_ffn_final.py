# 어텐션과 FFN은 각각 무엇을 하나: 다음 토큰 예측(손실 증가)과 분류(정확도 감소)를 같은 모양으로 나란히
import pathlib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=15
B="#2a6fdb"; O="#e8710a"; L="#9aa0a6"; S="#7fb2f0"
lab=["어텐션 끔","FFN 끔","둘 다 끔","어텐션 없이\n처음부터 학습"]; col=[B,O,L,S]
fig,(a,b)=plt.subplots(1,2,figsize=(17,6.8))
d1=[1.53,2.67,2.94,-0.03]
a.barh(lab,d1,color=col,height=.6); a.invert_yaxis(); a.axvline(0,color="#333",lw=1)
for i,x in enumerate(d1): a.text(x+(0.06 if x>=0 else -0.06),i,f"{x:+.2f}",va="center",ha="left" if x>=0 else "right",fontsize=16,fontweight="bold")
a.set_xlim(-0.5,3.5); a.set_xlabel("다음 토큰 손실이 얼마나 늘었나 (클수록 그 부품이 중요)")
a.set_title("① 다음 토큰 예측: FFN이 더 중요\n어텐션 없이 처음부터 배워도 손실이 같다",loc="left",fontsize=16,fontweight="bold")
d2=[-22.2,-19.8,-27.3,-16.5]
b.barh(lab,d2,color=col,height=.6); b.invert_yaxis(); b.axvline(0,color="#333",lw=1)
for i,x in enumerate(d2): b.text(x-0.5,i,f"{x:.1f}%p",va="center",ha="right",fontsize=16,fontweight="bold")
b.set_xlim(-33,2); b.set_xlabel("분류 정확도가 얼마나 떨어졌나 (기준 80.3%, 찍기 50%)")
b.set_title("② 리뷰 분류: 어텐션도 FFN도 없으면 안 된다\n어텐션 없이 처음부터 배워도 59.8%에 머문다",loc="left",fontsize=16,fontweight="bold")
for ax in (a,b):
    ax.grid(axis="x",alpha=.3)
    for s_ in ("top","right"): ax.spines[s_].set_visible(False)
fig.text(0.01,-0.04,"끔 = 학습된 최종 모델(138만 자)에서 그 부품만 끈 것(어텐션: 자기 자신만 보게, FFN: 출력 0). '어텐션 없이 처음부터 학습'은 10만 자 백본 계열에서 사전 학습 · 미세 튜닝을 다시 한 것",fontsize=12.5,color="#555")
fig.tight_layout(); fig.savefig(pathlib.Path(__file__).resolve().parent/"e8_attn_ffn_final.png",dpi=150,bbox_inches="tight"); print("ok")
