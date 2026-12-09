# 헤드는 각자 다른 일을 하나: 138만 자 백본에서 성격이 다른 헤드 3개를 골라 학습 전과 나란히 그린다. 새 학습 없음.
# 헤드 고르기 기준은 e8_attention_shift.json(검증 글 40조각 평균): 바로 앞 비율 최대, 지금 리뷰 안 비율 최대(블록 3~8), 평균 거리 최대
import sys, torch, numpy as np, matplotlib
from pathlib import Path
ROOT=Path.cwd(); sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"train_tune_optimized"))
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from model import GPTModel
import e8_tune_finetune as m
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name(); plt.rcParams["axes.unicode_minus"]=False
cfg=m.BACKBONES["e7best"]; tok=m.load_tokenizer()
TEXT="시간 아깝다 최악\n이 영화 정말 재밌다 배우 연기도 좋고 음악도 좋았다"
HEADS=[(0,3,"블록 1 · 헤드 4: 바로 앞 글자 (평균 92%)"),(4,0,"블록 5 · 헤드 1: 지금 리뷰 안 가까운 곳 (85%, 평균 6.6토큰 앞)"),(1,1,"블록 2 · 헤드 2: 멀리 고르게 (평균 34토큰 앞)")]
def head_tables(model):
    ids=tok.encode(TEXT); W=[]; hs=[]
    for b in model.trf_blocks:
        def h(mod,i,o,b=b): _,w=b.att(o,return_attention_weights=True); W.append(w[0])
        hs.append(b.norm1.register_forward_hook(h))
    with torch.no_grad(): model(torch.tensor([ids]))
    for k in hs: k.remove()
    groups=[]; buf=b""; cur=[]
    for i,t in enumerate(ids):
        buf+=tok.id_to_token[t]; cur.append(i)
        try:
            s=buf.decode("utf-8"); groups.append(((s.strip()+"(줄)") if "\n" in s else (s.strip() or "␣"),cur)); buf=b""; cur=[]
        except UnicodeDecodeError: pass
    out=[]
    for L,H,_ in HEADS:
        A=W[L][H]; out.append(torch.stack([torch.stack([A[g[-1],h].sum() for _,h in groups]) for _,g in groups]).numpy())
    return out,[t for t,_ in groups]
torch.manual_seed(0); g0=GPTModel(cfg)
g1=GPTModel(cfg); g1.load_state_dict(torch.load(ROOT/"data/e8_backbone_e7best_full.pth",map_location="cpu",weights_only=True)["model_state_dict"])
fig,axs=plt.subplots(2,3,figsize=(21,15))
for r,(rname,g) in enumerate([("학습 전",g0),("사전 학습 138만 자",g1)]):
    g.eval(); tabs,lab=head_tables(g); T=len(lab); nl=[i for i,t in enumerate(lab) if "(줄)" in t][0]
    for c,(A,(L,H,name)) in enumerate(zip(tabs,HEADS)):
        ax=axs[r,c]; An=A.copy()
        for i in range(T): An[i,i+1:]=np.nan
        im=ax.imshow(An,cmap="Reds",vmin=0,vmax=0.8)
        ax.axhline(nl+0.5,color="#2a6fdb",lw=1.3,ls="--"); ax.axvline(nl+0.5,color="#2a6fdb",lw=1.3,ls="--")
        ax.set_xticks(range(T)); ax.set_xticklabels(lab,fontsize=11,rotation=90); ax.set_yticks(range(T)); ax.set_yticklabels(lab,fontsize=11)
        ax.set_title(f"{rname}\n{name}",fontsize=14,fontweight="bold",loc="left")
fig.colorbar(im,ax=axs,fraction=0.015,pad=0.02,label="어텐션 비율")
fig.suptitle("헤드는 각자 다른 일을 하나? → 학습 전에는 세 헤드가 같고, 138만 자를 읽은 뒤에는 바로 앞 · 지금 리뷰 · 먼 곳으로 나뉜다",fontsize=17,fontweight="bold",x=0.02,ha="left",y=0.95)
fig.text(0.02,0.06,"리뷰 두 개를 줄바꿈('(줄)', 파란 점선)으로 이어 넣었다. 위 줄 = 같은 블록 · 같은 헤드의 학습 전 무작위 가중치. 헤드 성격은 검증 글 40조각 평균으로 골랐다(팀원 PR #30과 같은 방법)",fontsize=12.5,color="#555")
fig.savefig(ROOT/"experiments/e8_report/e8_attention_heads_roles.png",dpi=110,bbox_inches="tight"); print("ok")
