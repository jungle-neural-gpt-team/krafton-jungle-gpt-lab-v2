# 사전 학습과 미세 튜닝은 분류 train의 어느 리뷰를 쓰나 (download_data.py와 실험 설정에서 옮긴 범위)
import pathlib, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name(); plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["font.size"]=15
B="#2a6fdb"; O="#e8710a"; G="#7d8590"; T="#1f9e75"; LG="#c9ced6"
rows=[("사전 학습 10만 자 (글만)",0,2654,B,"리뷰 1~2,654"),
      ("사전 학습 138만 자 (글만)",0,37782,O,"리뷰 1~37,782"),
      ("사전 학습 검증 글",37782,41068,LG,"37,783~41,068"),
      ("미세 튜닝 train · 기본 (글 + 정답)",0,24000,G,"리뷰 1~24,000 → 138만 자와 겹침"),
      ("미세 튜닝 train · 처음 보는 리뷰",40000,64000,T,"리뷰 40,001~64,000 → 겹침 없음")]
fig,ax=plt.subplots(figsize=(16,6.6))
for i,(name,a,b,c,lab) in enumerate(rows):
    ax.barh(i,b-a,left=a,color=c,height=0.6)
    ax.text(b+700,i,lab,va="center",fontsize=14,fontweight="bold",color="#333")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows],fontsize=15); ax.invert_yaxis()
ax.axvspan(0,37782,color=O,alpha=.06)
ax.set_xlim(0,88000); ax.set_xticks(range(0,80001,10000)); ax.set_xticklabels([f"{x:,}" for x in range(0,80001,10000)])
ax.set_xlabel("분류 train 리뷰 번호 (전체 137,996개, 섞은 뒤 순서)")
for s_ in ("top","right"): ax.spines[s_].set_visible(False)
ax.grid(axis="x",alpha=.3)
ax.set_title("사전 학습과 미세 튜닝은 어느 리뷰를 쓰나? → 기본 설정은 겹쳐서, 겹치지 않는 리뷰로도 다시 했다",loc="left",fontsize=17,fontweight="bold")
fig.text(0.01,-0.04,"사전 학습 글 = 분류 train 리뷰의 글을 앞에서부터 이어 붙인 것(라벨 없음). 분류 val(6천) · test(1만)는 별도 파일이라 사전 학습 글에 들어가지 않는다",fontsize=13,color="#555")
fig.tight_layout(); fig.savefig(pathlib.Path(__file__).resolve().parent/"e8_data_flow.png",dpi=150,bbox_inches="tight"); print("ok")
