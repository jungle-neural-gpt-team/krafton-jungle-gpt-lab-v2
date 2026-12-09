# 사용: python make_e8_attention.py attn_stats.json [비교용 json]
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "NotoSansCJK" in f or "NanumGothic" in f or "AppleSDGothic" in f:
        fm.fontManager.addfont(f)
plt.rcParams["font.family"]=[fm.FontProperties(fname=f).get_name() for f in fm.findSystemFonts() if "NotoSansCJK" in f or "NanumGothic" in f or "AppleSDGothic" in f][:1] or ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=14
d=json.load(open(sys.argv[1]))
keys=[("max","가장 진한 칸 (한 곳에 몰아 보는 정도)",0.0566),("inrev","지금 리뷰 안을 보는 비율",0.447),("dist","평균 몇 토큰 앞을 보나",32.0)]
fig,axs=plt.subplots(1,3,figsize=(17,5.2))
L=np.arange(1,len(d["after"])+1)
for ax,(k,title,uni) in zip(axs,keys):
    b=np.array([r[k] for r in d["before"]]); a=np.array([r[k] for r in d["after"]])
    ax.fill_between(L,b.min(1),b.max(1),color="#9aa0a6",alpha=.3)
    ax.plot(L,b.mean(1),"o-",color="#5f6368",lw=2,label="학습 전 (같은 시드)")
    ax.fill_between(L,a.min(1),a.max(1),color="#2a6fdb",alpha=.2)
    ax.plot(L,a.mean(1),"o-",color="#2a6fdb",lw=2.5,label="학습 후 (10만 자)")
    ax.axhline(uni,ls="--",color="#999",lw=1.2,label="모든 앞 토큰을 고르게 볼 때")
    lim={"max":(0,0.3),"inrev":(0.3,0.65),"dist":(10,40)}[k]; ax.set_ylim(*lim)
    ref={"max":(0.14,0.24),"inrev":(0.46,0.59),"dist":(13,22)}[k]
    ax.axhspan(*ref,color="#e8710a",alpha=.12,label="참고: 팀원 Basic 모델(150만 자) 뒤쪽 블록 범위")
    ax.set_title(title,fontsize=15); ax.set_xlabel("블록"); ax.set_xticks(L); ax.grid(alpha=.3)
axs[1].legend(fontsize=11,loc="upper left")
fig.suptitle("사전 학습 글 10만 자로 배운 384 · 8의 어텐션: 한 곳에 몰아 보는 법은 배웠지만(왼쪽), 어디를 볼지는 거의 못 배웠다(가운데 · 오른쪽)",fontsize=16)
fig.text(0.5,0.005,"검증 텍스트 128토큰 조각 40개, 헤드 4개의 평균(선)과 범위(띠). 리뷰 경계 = 줄바꿈. 주황 띠는 vocab · 데이터가 달라 참고용",ha="center",fontsize=12,color="#555")
fig.tight_layout(rect=[0,0.03,1,0.93]); fig.savefig(sys.argv[2] if len(sys.argv)>2 else "e8_attention_heads.png",dpi=130)
