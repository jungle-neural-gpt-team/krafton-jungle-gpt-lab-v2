# 모델을 키우고 글을 더 읽히면 어떤 리뷰가 좋아지나 (e8_review_types.json에서 그림)
import json, pathlib, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name(); plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=14
HERE=pathlib.Path(__file__).resolve().parent
d=json.load(open(HERE/"e8_review_types.json",encoding="utf-8"))["groups"]
items=sorted(d.items(),key=lambda kv:kv[1]["final"]-kv[1]["small"])
labels=[f"{k} ({v['n']:,})" for k,v in items]; sm=[v["small"]*100 for _,v in items]; fi=[v["final"]*100 for _,v in items]; tf=[v["tfidf"]*100 for _,v in items]
y=np.arange(len(items)); fig,ax=plt.subplots(figsize=(14,0.62*len(items)+2.2))
for yi,a,b in zip(y,sm,fi): ax.plot([a,b],[yi,yi],color="#9fc0ee" if b>=a else "#f2b8b5",lw=4,zorder=1)
ax.scatter(sm,y,s=120,color="#9aa0a6",zorder=3,label="작은 모델 128 · 2, 사전 학습 10만 자")
ax.scatter(fi,y,s=150,color="#2a6fdb",zorder=3,label="최종 모델 384 · 8, 사전 학습 138만 자")
ax.scatter(tf,y,marker="|",s=260,color="#e8710a",lw=3,zorder=2,label="참고: TF-IDF")
for yi,a,b in zip(y,sm,fi):
    g=b-a; ax.text(max(a,b)+0.5,yi+0.05,f"{g:+.1f}%p",va="center",fontsize=13.5,fontweight="bold",color="#c5221f" if g>=4 else ("#2a6fdb" if g>=0 else "#777"))
ax.set_yticks(y); ax.set_yticklabels(labels,fontsize=13); ax.set_xlabel("test 정확도 (%), 같은 test 리뷰 1만 개를 종류별로 나눔 (괄호 = 개수)")
ax.set_xlim(72,96); ax.grid(axis="x",alpha=.3); ax.legend(loc="upper right",fontsize=12)
ax.set_title("모델을 키우고 글을 더 읽히면 어떤 리뷰가 좋아지나? → 문맥이 필요한 리뷰(평점 언급 · 긴 · 뒤집힘 · 말줄임)",loc="left",fontsize=15,fontweight="bold")
fig.tight_layout(); fig.savefig(HERE/"e8_weak_reviews.png",dpi=150); print("ok")
