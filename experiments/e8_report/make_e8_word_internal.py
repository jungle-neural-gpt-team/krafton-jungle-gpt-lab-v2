# 다음 토큰 맞히기: 단어를 이어 가는 조각(지금 토큰만 봐도 됨) vs 새 단어의 첫 조각(앞 문맥이 필요할 수 있음)
import glob, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fs=[f for f in glob.glob("/usr/share/fonts/**/*.tt[fc]",recursive=True)+glob.glob("/System/Library/Fonts/**/*",recursive=True) if any(k in f for k in ["NotoSansCJK","AppleSDGothic","Nanum"])]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
# 실제 어휘 1,000 BPE로 쪼갠 결과 (data/nsmc_bpe_vocab_light.json)
toks=["연기","는","좋은","데","스토리","가","너무","지루","했","다"]
start=[True,False,True,False,True,False,True,True,False,False]   # 앞에 띄어쓰기 = 새 단어의 첫 조각
IN,ST="#2a6fdb","#e8871e"
fig=plt.figure(figsize=(13,3.5))
a=fig.add_axes([0.02,0.40,0.96,0.58]); a.axis("off"); a.set_xlim(0,len(toks)); a.set_ylim(0,1.35)
for i,(t,s) in enumerate(zip(toks,start)):
    c=ST if s else IN
    a.add_patch(FancyBboxPatch((i+0.07,0.3),0.86,0.42,boxstyle="round,pad=0.02,rounding_size=0.12",fc=c,ec="none",alpha=0.9))
    a.text(i+0.5,0.51,t,ha="center",va="center",fontsize=17,fontweight="bold",color="white")
for i,sflag in enumerate(start):
    if i>0 and not sflag:
        a.add_patch(FancyArrowPatch((i+0.45,0.74),(i-0.45,0.74),connectionstyle="arc3,rad=0.6",arrowstyle="-|>",mutation_scale=16,lw=2.4,color="#d62728"))
a.text(0,1.33,"예: \"배우들 연기는 좋은데 스토리가 너무 지루했다\"를 어휘 1,000 BPE로 쪼갠 조각 (색 = 그 조각을 맞힐 때)",fontsize=13,fontweight="bold",va="top")
a.text(0,0.12,"■ 단어를 이어 가는 조각: 바로 앞 조각만 보면 거의 맞힘 (지루 → 했 → 다)",color=IN,fontsize=13,fontweight="bold",va="center")
a.text(5.2,0.12,"■ 새 단어의 첫 조각: 앞 내용을 봐야 짐작 (너무 → 지루? 재미?)",color=ST,fontsize=13,fontweight="bold",va="center")
b=fig.add_axes([0.02,0.13,0.96,0.2]); b.axis("off"); b.set_xlim(0,100); b.set_ylim(0,1)
b.barh(0.5,74,height=0.8,color=IN,left=0); b.barh(0.5,26,height=0.8,color=ST,left=74.4)
b.text(37,0.5,"리뷰 전체에서 맞힐 토큰의 74%: 이어 가는 조각",ha="center",va="center",color="white",fontsize=14,fontweight="bold")
b.text(87.2,0.5,"26%: 새 단어의 첫 조각",ha="center",va="center",color="white",fontsize=14,fontweight="bold")
fig.savefig("e8_word_internal.png",dpi=150,bbox_inches="tight"); print("ok")
