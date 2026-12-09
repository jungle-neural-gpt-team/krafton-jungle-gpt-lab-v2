# 새 단어의 첫 조각을 맞힐 때: 바로 앞(문법)과 더 먼 앞(뜻)을 함께 봐야 한다
import glob, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
fs=[f for f in glob.glob("/usr/share/fonts/**/*.tt[fc]",recursive=True)+glob.glob("/System/Library/Fonts/**/*",recursive=True) if any(k in f for k in ["NotoSansCJK","AppleSDGothic","Nanum"])]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
toks=["연기","는","좋은","데","스토리","가","너무","?"]
cols=["#c9ced6"]*8; cols[2]=cols[3]="#d62728"; cols[4]=cols[5]="#2ca02c"; cols[6]="#2a6fdb"; cols[7]="#e8871e"
fig,a=plt.subplots(figsize=(13,4.6)); a.axis("off"); a.set_xlim(-0.2,8.2); a.set_ylim(-1.5,2.6)
for i,(t,c) in enumerate(zip(toks,cols)):
    a.add_patch(FancyBboxPatch((i+0.08,0.3),0.84,0.6,boxstyle="round,pad=0.02,rounding_size=0.12",fc=c,ec="none"))
    a.text(i+0.5,0.6,t,ha="center",va="center",fontsize=18,fontweight="bold",color="white" if c!="#c9ced6" else "#555")
q=7.5
def arc(x,h,c,lab):
    a.add_patch(FancyArrowPatch((q,0.95),(x,0.95),connectionstyle=f"arc3,rad={h}",arrowstyle="-|>",mutation_scale=18,lw=2.5,color=c))
arc(6.5,0.6,"#2a6fdb",""); arc(5.0,0.5,"#2ca02c",""); arc(3.0,0.42,"#d62728","")
a.text(6.5,0.15,"바로 앞 '너무'\n→ 이것만으로는 재미? 지루?",ha="center",va="top",fontsize=12.5,fontweight="bold",color="#2a6fdb")
a.text(5.0,-0.65,"2~3칸 앞 '스토리가'\n→ 스토리에 대한 평가",ha="center",va="top",fontsize=12.5,fontweight="bold",color="#2ca02c")
a.text(3.0,0.15,"4~5칸 앞 '좋은데'\n→ 뒤에 반대 내용(나쁜 말)이 온다",ha="center",va="top",fontsize=12.5,fontweight="bold",color="#d62728")
a.text(7.6,-0.65,"정답: 지루",ha="center",va="top",fontsize=12.5,fontweight="bold",color="#e8871e")
a.text(-0.1,2.55,"새 단어의 첫 조각 맞히기: 바로 앞뿐 아니라 더 먼 앞까지 봐야 맞힐 수 있다",fontsize=13.5,fontweight="bold",va="top")
fig.savefig("e8_wordstart_example.png",dpi=150,bbox_inches="tight"); print("ok")
