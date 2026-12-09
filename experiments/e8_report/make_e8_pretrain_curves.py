# 사전 학습 train · val loss 곡선 (e8_pretrain.json, Light 10만 자, 25 step마다 평가)
import json, pathlib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=14
H=pathlib.Path(__file__).resolve().parent; d=json.load(open(H/"e8_pretrain.json"))
fig,axs=plt.subplots(1,2,figsize=(16,5.6),sharey=True)
for ax,(k,title) in zip(axs,[("light","과제 크기 128 · 2 · 4 (파라미터 67만)"),("e7best","최종 백본 384 · 8 · 4 (파라미터 1,500만)")]):
    L=d[k]["log"]; s=[r["step"] for r in L]
    ax.plot(s,[r["train"] for r in L],color="#2a6fdb",lw=2.2,label="train loss")
    ax.plot(s,[r["val"] for r in L],color="#e8710a",lw=2.6,label="val loss")
    b=min(L,key=lambda r:r["val"]); ax.plot(b["step"],b["val"],"o",color="#e8710a",ms=10)
    ax.annotate(f"최저 val {b['val']:.3f} @ {b['step']} step\n(이 지점을 저장)",(b["step"],b["val"]),xytext=(0.45,0.55),textcoords="axes fraction",fontsize=12,arrowprops=dict(arrowstyle="->",color="#555"))
    ax.set_title(title,fontsize=15,loc="left"); ax.set_xlabel("학습 step (배치 8 × 128토큰)"); ax.grid(alpha=.3)
axs[0].set_ylabel("다음 토큰 손실 (낮을수록 좋음)"); axs[0].legend(fontsize=13); axs[0].set_ylim(3.3,7.0)
fig.suptitle("사전 학습 (NSMC 리뷰 글 10만 자, 맥 MPS): 큰 모델은 475 step에 최저를 찍고 train만 계속 내려가 조기 종료",fontsize=15)
fig.tight_layout(rect=[0,0,1,0.93]); fig.savefig(H/"e8_pretrain_curves.png",dpi=140)
