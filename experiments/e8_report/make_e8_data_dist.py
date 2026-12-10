# 데이터 분포 그림: 글 길이와, 맞혀야 할 토큰이 같은 입력 시퀀스에서 몇 칸 앞에 나왔었나 (한국어 리뷰 vs 영어 희곡, 어휘 1,000)
import glob, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fs=[f for f in glob.glob("/usr/share/fonts/**/*.tt[fc]",recursive=True)+glob.glob("/System/Library/Fonts/**/*",recursive=True) if any(k in f for k in ["NotoSansCJK","AppleSDGothic","Nanum"])]
for f in fs: fm.fontManager.addfont(f)
if fs: plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name()
plt.rcParams["font.size"]=13
d=json.load(open("e8_data_dist.json")); K,E=d["한국어 리뷰"],d["영어 희곡"]
CK,CE="#2a6fdb","#e8590c"
fig,(a1,a2)=plt.subplots(1,2,figsize=(15,5.2),gridspec_kw={"width_ratios":[1,1.15]})
bins=np.arange(0,132,4)
a1.hist(np.clip(K["lens"],0,128),bins=bins,color=CK,alpha=.75,label=f"한국어 리뷰 (중앙값 {K['median_len']:.0f}토큰)",density=True)
a1.hist(np.clip(E["lens"],0,128),bins=bins,histtype="step",lw=2.4,color=CE,label=f"영어 희곡 대사 (중앙값 {E['median_len']:.0f}토큰)",density=True)
a1.set_xlabel("글 하나의 길이 (토큰, 128 이상은 128에)"); a1.set_ylabel("비율"); a1.set_yticks([])
a1.legend(frameon=False,fontsize=12); a1.set_title("① 리뷰는 짧다: 71%가 32토큰 이하",loc="left",fontweight="bold",fontsize=14)
L=["1~2칸 앞","3~8칸 앞","9~32칸 앞","33~127칸 앞","앞에 없음"]; x=np.arange(5); w=.38
a2.bar(x-w/2-.01,np.array(K["dist"])*100,w,color=CK,label="한국어 리뷰"); a2.bar(x+w/2+.01,np.array(E["dist"])*100,w,color=CE,label="영어 희곡")
for xx,v in list(zip(x-w/2,K["dist"]))+list(zip(x+w/2,E["dist"])): a2.text(xx,v*100+1.2,f"{v*100:.0f}%",ha="center",fontsize=12,fontweight="bold")
a2.set_xticks(x); a2.set_xticklabels(L); a2.set_ylim(0,92); a2.set_ylabel("맞혀야 할 토큰 중 비율 (%)")
a2.set_xlabel("맞혀야 할 토큰이 같은 입력 시퀀스(128칸)에서 마지막으로 나온 곳")
a2.legend(frameon=False,loc="upper left"); a2.set_title("② 맞혀야 할 토큰의 약 80%는 앞에 나온 적이 없다",loc="left",fontweight="bold",fontsize=14)
for a in (a1,a2): [a.spines[s].set_visible(False) for s in ("top","right")]
a2.grid(axis="y",alpha=.3)
fig.text(0.01,-0.04,"두 데이터 모두 어휘 1,000의 BPE. ①은 글 5,000개 표본(리뷰 한 줄, 희곡은 빈 줄로 나눈 대사 하나). ②는 각 데이터 앞 40만 자를 128토큰씩 자른 입력 시퀀스.",fontsize=11,color="#555")
fig.tight_layout(); fig.savefig("e8_data_dist.png",dpi=140,bbox_inches="tight"); print("ok")
