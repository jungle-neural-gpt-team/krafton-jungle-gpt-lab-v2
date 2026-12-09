# 데이터 흐름 그림. 숫자는 download_data.py 출력과 nsmc_sentiment_train.jsonl에서 센 값
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pathlib
plt.rcParams["font.family"]=["AppleGothic","Noto Sans CJK KR","Noto Sans CJK JP"]; plt.rcParams["axes.unicode_minus"]=False
B="#257de0"; O="#f47230"; G="#9c9c9c"; LG="#eeeeee"; T="#191919"; T2="#666666"; GR="#00b894"
fig=plt.figure(figsize=(17,8.2))
a=fig.add_axes([0.02,0.42,0.96,0.47]); a.set_xlim(0,100); a.set_ylim(0,40); a.axis("off")
def box(x,y,w,h,txt,fc="white",ec=T2,bold=False,fs=12):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.2",fc=fc,ec=ec,lw=1.4))
    a.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs,color=T,fontweight="bold" if bold else "normal")
def arrow(x1,y1,x2,y2,txt=None,dy=1.2):
    a.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=T2,lw=1.3))
    if txt: a.text((x1+x2)/2,(y1+y2)/2+dy,txt,ha="center",fontsize=10.5,color=T2)
box(0.5,24,15,9,"NSMC 원본\nratings_train.txt\n15만 리뷰",fc=LG,bold=True)
box(0.5,3,15,9,"NSMC 원본\nratings_test.txt\n5만 리뷰",fc=LG,bold=True)
arrow(16.5,28.5,24,34.5,"섞기 · 8%"); arrow(16.5,28.5,24,23,"나머지 92%",dy=-3.2)
box(24.5,31,19,7,"분류 val\n11,999개",ec=GR)
box(24.5,17,19,10,"분류 train\n137,996개 리뷰",ec=B,bold=True)
arrow(16.5,7.5,24,7.5)
box(24.5,3,19,9,"분류 test\n49,997개",ec=GR)
arrow(44.5,22,53,22,"글만 앞에서부터\n150만 자까지",dy=2.0)
box(53.5,17,18,10,"사전 학습 텍스트\n리뷰 41,068개의 글",ec=O,bold=True)
arrow(72.5,24,80,31,"92%"); arrow(72.5,20,80,13,"8%")
box(80.5,27,19,9,"nsmc_lm_train.txt\n1,378,687자\n(리뷰 1~37,782번)",ec=O)
box(80.5,9,19,9,"nsmc_lm_val.txt\n121,314자\n(리뷰 37,783~41,068번)",ec=O)
a.text(0.5,39.5,"① 파일이 만들어지는 방식 (download_data.py)",fontsize=13,fontweight="bold",color=T)
a.text(34,0.2,"val · test 리뷰는 사전 학습 텍스트에 들어가지 않는다",ha="center",fontsize=11,color=GR)
# ② ranges
b=fig.add_axes([0.05,0.08,0.92,0.26])
rows=[("미세 튜닝 train: 분류 train 앞 2만 4천 개 (문장 + 정답)",0,24000,G),
      ("사전 학습, Light 설정에서 범위만 확대: lm_train 전부 138만 자 (문장만, Basic 아님)",0,37782,O),
      ("사전 학습, Light 설정 그대로: lm_train 앞 10만 자 (문장만)",0,2654,B)]
for i,(lab,s,e,c) in enumerate(rows):
    b.barh(i,e-s,left=s,height=0.55,color=c)
    b.text(e+600,i,f"{lab}\n리뷰 1~{e:,}번",va="center",fontsize=11.5,color=T)
b.set_xlim(0,82000); b.set_yticks([]); b.set_xlabel("분류 train 리뷰 번호 (섞은 뒤 순서). 세 막대 모두 1번부터 시작해서 겹친다",color=T2,fontsize=11)
for s in ("top","right","left"): b.spines[s].set_visible(False)
b.axvspan(0,24000,color=G,alpha=0.08)
b.set_title("② 어느 부분을 썼나: 파일 전부를 읽은 백본(주황)은 미세 튜닝 리뷰 2만 4천 개(회색)의 문장을 이미 읽은 상태였다",fontsize=12,fontweight="bold",loc="left",color=T)
fig.suptitle("Day 8 데이터: 사전 학습 텍스트와 분류 데이터의 관계",fontsize=15,fontweight="bold",color=T,y=0.985)
fig.savefig(pathlib.Path(__file__).resolve().parent/"e8_data_flow.png",dpi=160)
