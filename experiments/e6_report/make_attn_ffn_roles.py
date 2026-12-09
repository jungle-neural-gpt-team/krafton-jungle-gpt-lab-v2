# 어텐션과 FFN의 역할 비교 그림. 숫자는 이미 있는 결과에서 옮겨 적음 (새 학습 없음)
#  ① e6_report.md 표 (Light, 차원 128, 1,500 step, 시드 0·1·2 평균)
#  ② e5_2 / e6 토큰별 이득 (숏컷 + LN, 시드 0·1·2), 토큰 개수는 e6_3_report.md (검증 토큰 16,384개)
import pathlib, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=14
B="#2a6fdb"; O="#e8710a"; G="#9aa0a6"; T="#222"
fig,(a,b)=plt.subplots(1,2,figsize=(17,6.2),gridspec_kw={"width_ratios":[1,1.25]})
# ①
x=np.array([0,1]); w=0.36
h0=[5.404,4.943]; h16=[5.177,4.959]
a.bar(x-w/2,h0,w,color=G,label="어텐션 없음 (헤드 0)"); a.bar(x+w/2,h16,w,color=B,label="어텐션 있음 (헤드 16)")
for xi,v in zip(x-w/2,h0): a.text(xi,v+.01,f"{v:.3f}",ha="center",fontsize=13)
for xi,v in zip(x+w/2,h16): a.text(xi,v+.01,f"{v:.3f}",ha="center",fontsize=13)
a.set_xticks(x); a.set_xticklabels(["숏컷 + LN\n(FFN 없음)","숏컷 + LN + FFN\n(완전한 블록)"])
a.set_ylim(4.8,5.55); a.set_ylabel("val loss (낮을수록 좋음)")
a.text(0,5.45,"어텐션 효과 −0.23",color=B,ha="center",fontsize=13)
a.text(1,5.00,"어텐션 효과 +0.016",color=B,ha="center",fontsize=13)
a.text(0.5,5.30,"FFN을 넣자\n−0.22 ~ −0.46",color=O,ha="center",fontsize=15,fontweight="bold")
a.set_title("① 다음 토큰 손실을 내린 건 FFN이었다",loc="left",fontsize=15,fontweight="bold")
a.legend(fontsize=12,loc="upper right",bbox_to_anchor=(1,0.93)); a.grid(axis="y",alpha=.3)
# ②
kinds=["새 단어의 시작\n예: '이 영화' → ' 진짜'","띄어쓰기 · 줄바꿈\n(단어 · 리뷰가 끝나는 곳)","단어 안쪽\n예: '재' → '밌'","ㅋㅋ · ㅠㅠ"]
gain=[0.30,0.29,0.23,0.01]; share=[3246,343,11852,232]; tot=16384
cols=[B,B,G,G]; bars=b.bar(range(4),gain,color=cols,width=.6)
for i,(g,s) in enumerate(zip(gain,share)):
    b.text(i,g+.008,f"+{g:.2f}",ha="center",fontsize=14,fontweight="bold")
    b.text(i,-0.035,f"검증 토큰의 {100*s/tot:.0f}%",ha="center",fontsize=12,color="#555")
b.set_xticks(range(4)); b.set_xticklabels(kinds,fontsize=12); b.tick_params(axis="x",pad=24)
b.set_ylim(-0.05,0.36); b.axhline(0,color="#555",lw=.8)
b.set_ylabel("앞 문맥을 보게 했을 때 줄어든 손실")
b.set_title("② 맞힐 토큰 종류별 어텐션의 도움: 새 단어를 고를 때 가장 컸다",loc="left",fontsize=15,fontweight="bold")
b.grid(axis="y",alpha=.3)
fig.suptitle("어텐션은 위치 사이를 옮기고, FFN은 위치 안에서 바꾼다  ·  NSMC 리뷰 글 10만 자(Light), 차원 128, 1,500 step, 시드 0 · 1 · 2",fontsize=16)
fig.text(0.5,0.01,"① 마지막 step의 val loss. ② (방금 토큰만 보는 모델의 손실) − (앞 토큰까지 보는 모델의 손실), 숏컷 + LN 모델. 맞힐 토큰의 72%가 단어 안쪽이라 다음 토큰 손실에서는 FFN의 몫이 컸다",ha="center",fontsize=11.5,color="#555")
fig.tight_layout(rect=[0,0.04,1,0.94])
fig.savefig(pathlib.Path(__file__).resolve().parent/"attn_ffn_roles.png",dpi=140)
