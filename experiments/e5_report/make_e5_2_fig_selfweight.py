# 숏컷이 없으면 어텐션이 자기 자신에게 비율을 더 주나? 숏컷 없음 / 있음 모델(Day 5-2, 시드 0)의 자기 자신 비율을 앞 토큰 수별로
import numpy as np, matplotlib, pathlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.image as mpimg
from matplotlib import font_manager as fm
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name(); plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=14
HERE=pathlib.Path(__file__).resolve().parent
none,res,uni=np.load(HERE/"e5_2_selfweight.npy")
fig,(a,b)=plt.subplots(1,2,figsize=(20,7.2),gridspec_kw=dict(width_ratios=[1.25,1]))
a.imshow(mpimg.imread(HERE/"e5_2_fig_position.png")); a.axis("off")
a.set_title("① 숏컷이 없으면 앞 문맥이 적은 위치에서 손실이 늘었다",loc="left",fontsize=16,fontweight="bold")
bins=[(1,4,"1~3개"),(4,16,"4~15개"),(16,64,"16~63개"),(64,128,"64~127개")]
xs=np.arange(len(bins)); w=0.36
nv=[none[a_:b_].mean() for a_,b_,_ in bins]; rv=[res[a_:b_].mean() for a_,b_,_ in bins]; uv=[uni[a_:b_].mean() for a_,b_,_ in bins]
b.bar(xs-w/2,[n/u for n,u in zip(nv,uv)],w,color="#e8710a",label="숏컷 없음")
b.bar(xs+w/2,[r/u for r,u in zip(rv,uv)],w,color="#2a6fdb",label="숏컷 있음")
for k in range(len(bins)):
    b.text(xs[k]-w/2,nv[k]/uv[k]+0.01,f"{nv[k]*100:.1f}%",ha="center",fontsize=13,fontweight="bold")
    b.text(xs[k]+w/2,rv[k]/uv[k]+0.01,f"{rv[k]*100:.1f}%",ha="center",fontsize=13)
b.axhline(1,color="#777",ls="--",lw=1.2,label="앞을 고르게 볼 때 = 1")
b.set_xticks(xs); b.set_xticklabels([t for *_,t in bins]); b.set_xlabel("앞 토큰 수")
b.set_ylabel("자기 자신에게 준 비율 ÷ 고르게 볼 때"); b.set_ylim(0.8,1.45); b.grid(axis="y",alpha=.3); b.legend(fontsize=12.5,loc="upper right")
for s_ in ("top","right"): b.spines[s_].set_visible(False)
b.set_title("② 숏컷이 없으면 자기 자신을 더 본다 (막대 위 = 실제 비율)\n하지만 앞 토큰이 16개를 넘으면 그 비율은 3.5%뿐이다",loc="left",fontsize=16,fontweight="bold")
fig.suptitle("숏컷은 왜 필요한가? → 숏컷이 없으면 지금 토큰을 어텐션 비율로만 지켜야 하는데, 앞 토큰이 많아지면 그 비율이 몇 %로 줄어 지금 토큰이 흐려진다",fontsize=16,fontweight="bold",x=0.01,ha="left")
fig.text(0.01,-0.02,"②: Day 5-2와 같은 모델(임베딩 → 어텐션 1개 → 출력층, 차원 128 · 헤드 16, 시드 0), 검증 글 128토큰 조각 40개, 헤드 16개 평균. 1보다 크면 고르게 볼 때보다 자기 자신을 더 본 것",fontsize=12,color="#555")
fig.tight_layout(rect=(0,0,1,0.94)); fig.savefig(HERE/"e5_2_fig_shortcut_self.png",dpi=130,bbox_inches="tight"); print("ok")
