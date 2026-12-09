# 글을 더 읽히면 어텐션이 보는 곳이 달라지나: 같은 리뷰 두 개(줄바꿈으로 이음)를 학습 전 · 10만 자 · 138만 자 백본에 넣고
# 어텐션 표(블록 8개 · 헤드 4개 평균)를 나란히 그린다. 새 학습 없음.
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
TEXT="시간 아깝다 최악\n배우는 좋은데 스토리가 지루하다"
def table(model):
    ids=tok.encode(TEXT); W=[]; hs=[]
    for b in model.trf_blocks:
        def h(mod,i,o,b=b): _,w=b.att(o,return_attention_weights=True); W.append(w[0])
        hs.append(b.norm1.register_forward_hook(h))
    with torch.no_grad(): model(torch.tensor([ids]))
    for k in hs: k.remove()
    A=torch.stack(W).mean((0,1))
    groups=[]; buf=b""; cur=[]
    for i,t in enumerate(ids):
        buf+=tok.id_to_token[t]; cur.append(i)
        try: groups.append((buf.decode("utf-8"),cur)); buf=b""; cur=[]
        except UnicodeDecodeError: pass
    M=torch.stack([torch.stack([A[g[-1],h].sum() for _,h in groups]) for _,g in groups]).numpy()
    return M,[("줄" if t=="\n" else t.strip() or "␣") for t,_ in groups]
torch.manual_seed(0); models=[("학습 전 (무작위 가중치)",GPTModel(cfg))]
for name,f in [("사전 학습 10만 자","data/e8_backbone_e7best.pth"),("사전 학습 138만 자","data/e8_backbone_e7best_full.pth")]:
    g=GPTModel(cfg); g.load_state_dict(torch.load(ROOT/f,map_location="cpu",weights_only=True)["model_state_dict"]); models.append((name,g))
for _,g in models: g.eval()
fig,axs=plt.subplots(1,3,figsize=(21,7.6))
for ax,(name,g) in zip(axs,models):
    M,lab=table(g); T=len(lab); Mn=M.copy()
    for i in range(T): Mn[i,i+1:]=np.nan
    im=ax.imshow(Mn,cmap="Reds",vmin=0,vmax=0.5)
    ax.set_xticks(range(T)); ax.set_xticklabels(lab,fontsize=10.5,rotation=90); ax.set_yticks(range(T)); ax.set_yticklabels(lab,fontsize=10.5)
    nl=lab.index("줄"); ax.axhline(nl+0.5,color="#2a6fdb",lw=1.5,ls="--"); ax.axvline(nl+0.5,color="#2a6fdb",lw=1.5,ls="--")
    ax.set_title(name,fontsize=16,fontweight="bold")
axs[0].set_ylabel("보는 쪽 (쿼리)",fontsize=13); axs[1].set_xlabel("본 곳 (키)",fontsize=13)
fig.colorbar(im,ax=axs,fraction=0.015,pad=0.01,label="어텐션 비율")
fig.suptitle("글을 더 읽히면 어텐션이 보는 곳이 달라지나? → 10만 자는 학습 전처럼 앞을 고르게 보고, 138만 자는 지금 리뷰의 바로 앞을 본다",fontsize=16,fontweight="bold",x=0.02,ha="left",y=1.0)
fig.text(0.02,-0.06,"리뷰 두 개를 줄바꿈('줄', 파란 점선)으로 이어 넣었다. 점선 아래 줄들이 둘째 리뷰이고, 왼쪽 아래 칸이 둘째 리뷰가 첫째 리뷰를 본 비율이다. 모두 384 · 8 같은 구조, 블록 8개 · 헤드 4개 평균. 오른쪽 위는 인과 마스크",fontsize=12,color="#555")
fig.savefig(ROOT/"experiments/e8_report/e8_attention_shift.png",dpi=140,bbox_inches="tight"); print("ok")
