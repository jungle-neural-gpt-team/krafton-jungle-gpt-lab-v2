# 어텐션과 FFN은 각각 무엇을 하나: 다음 토큰 예측(손실 증가)과 분류(정확도 감소)를 같은 모양으로 나란히
import pathlib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=15
B="#2a6fdb"; O="#e8710a"; L="#9aa0a6"; S="#7fb2f0"
lab=["어텐션 끔","FFN 끔","둘 다 끔"]; col=[B,O,L]
fig,(a,b)=plt.subplots(1,2,figsize=(17,5.6))
d1=[1.53,2.67,2.94]
a.barh(lab,d1,color=col,height=.6); a.invert_yaxis(); a.axvline(0,color="#333",lw=1)
for i,x in enumerate(d1): a.text(x+(0.06 if x>=0 else -0.06),i,f"{x:+.2f}",va="center",ha="left" if x>=0 else "right",fontsize=16,fontweight="bold")
a.set_xlim(0,3.5); a.set_xlabel("다음 토큰 손실이 얼마나 늘었나 (클수록 그 부품이 중요)")
a.set_title("① 사전 학습 모델 (다음 토큰 예측)\n손실을 줄이는 데는 FFN의 몫이 더 크다",loc="left",fontsize=16,fontweight="bold")
d2=[-22.2,-19.8,-27.3]
b.barh(lab,d2,color=col,height=.6); b.invert_yaxis(); b.axvline(0,color="#333",lw=1)
for i,x in enumerate(d2): b.text(x-0.5,i,f"{x:.1f}%p",va="center",ha="right",fontsize=16,fontweight="bold")
b.set_xlim(-33,2); b.set_xlabel("분류 정확도가 얼마나 떨어졌나 (기준 80.3%, 찍기 50%)")
b.set_title("② 미세 튜닝한 분류기 (리뷰 감성)\n어텐션과 FFN 둘 다 크다 (어텐션이 조금 더)",loc="left",fontsize=16,fontweight="bold")
fig.canvas.draw()
for ax,k in ((a,1),(b,0)):
    t=ax.get_yticklabels()[k]; t.set_color("#d62728"); t.set_fontweight("bold")
    t.set_bbox(dict(boxstyle="round,pad=0.35",fc="none",ec="#d62728",lw=2.5))
for ax in (a,b):
    ax.grid(axis="x",alpha=.3)
    for s_ in ("top","right"): ax.spines[s_].set_visible(False)
fig.text(0.01,-0.04,"끔 = 다 학습된 최종 모델(138만 자)을 그대로 두고, 시험할 때만 그 부품을 막은 것(어텐션: 자기 자신만 보게, FFN: 출력 0)",fontsize=12.5,color="#555")
fig.tight_layout(); fig.savefig(pathlib.Path(__file__).resolve().parent/"e8_attn_ffn_final.png",dpi=150,bbox_inches="tight"); print("ok")
