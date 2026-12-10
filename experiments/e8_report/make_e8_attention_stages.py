# 학습하면 어텐션이 보는 곳이 어떻게 바뀌나: 같은 리뷰 하나를 학습 전 · 10만 자 · 138만 자 · 분류기에 넣고
# 어텐션 표(블록 8개 · 헤드 4개 평균, 글자 단위로 합침)를 2 × 2로 그린다. 새 학습 없음.
import sys, torch, numpy as np, matplotlib
from pathlib import Path
ROOT=Path.cwd(); sys.path.insert(0,str(ROOT/"src")); sys.path.insert(0,str(ROOT/"train_tune_optimized"))
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from model import GPTModel
from finetune import prepare_for_classification
import e8_tune_finetune as m
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
plt.rcParams["font.family"]=fm.FontProperties(fname=fs[0]).get_name(); plt.rcParams["axes.unicode_minus"]=False
cfg=m.BACKBONES["e7best"]; tok=m.load_tokenizer()
TEXT="배우들 연기는 좋은데 스토리가 너무 지루하고 최악이었다"
def table(model):
    ids=tok.encode(TEXT); W=[]; hs=[]
    for b in model.trf_blocks:
        def h(mod,i,o,b=b): _,w=b.att(o,return_attention_weights=True); W.append(w[0])
        hs.append(b.norm1.register_forward_hook(h))
    with torch.no_grad(): model(torch.tensor([ids]))
    for k in hs: k.remove()
    A=torch.stack(W).mean((0,1)); groups=[]; buf=b""; cur=[]
    for i,t in enumerate(ids):
        buf+=tok.id_to_token[t]; cur.append(i)
        try: groups.append((buf.decode("utf-8").strip(),cur)); buf=b""; cur=[]
        except UnicodeDecodeError: pass
    return torch.stack([torch.stack([A[g[-1],h].sum() for _,h in groups]) for _,g in groups]).numpy(),[t for t,_ in groups]
torch.manual_seed(0); M=[("① 학습 전: 특정 칸을 고르지 못함",GPTModel(cfg))]
for name,f in [("② 사전 학습 10만 자: ①과 거의 같음","data/e8_backbone_e7best.pth"),("③ 사전 학습 138만 자: 바로 앞 칸이 진함","data/e8_backbone_e7best_full.pth")]:
    g=GPTModel(cfg); g.load_state_dict(torch.load(ROOT/f,map_location="cpu",weights_only=True)["model_state_dict"]); M.append((name,g))
c=torch.load(ROOT/"data/e8_classifier_full.pth",map_location="cpu",weights_only=True)
g=prepare_for_classification(GPTModel(cfg),num_classes=1); g.load_state_dict(c["model_state_dict"]); M.append(("④ 미세 튜닝한 분류기: 마지막 줄이 감성 단어로",g))
for _,g in M: g.eval()
fig,axs=plt.subplots(2,2,figsize=(17,16))
for k,(ax,(name,g)) in enumerate(zip(axs.flat,M)):
    A,lab=table(g); T=len(lab); An=A.copy()
    for i in range(T): An[i,i+1:]=np.nan
    im=ax.imshow(An,cmap="Reds",vmin=0,vmax=0.4)
    ax.set_xticks(range(T)); ax.set_xticklabels(lab,fontsize=13); ax.set_yticks(range(T)); ax.set_yticklabels(lab,fontsize=13)
    ax.set_title(name,fontsize=18,fontweight="bold",loc="left")
    if k==2:
        for i in range(1,T): ax.add_patch(plt.Circle((i-1,i),0.46,fill=False,ec="#1f3fbf",lw=2.6))
    if k==3:
        ax.add_patch(plt.Rectangle((-0.5,T-1.5),T,1,fill=False,ec="#2a6fdb",lw=3.5))
        for j in range(T):
            if A[-1,j]>=0.1: ax.text(j,T-1,f"{A[-1,j]*100:.0f}",ha="center",va="center",fontsize=12,fontweight="bold",color="white" if A[-1,j]>0.2 else "#333")
    ax.set_xlabel("키 토큰 (보이는 쪽)",fontsize=14); ax.set_ylabel("쿼리 토큰 (보는 쪽)",fontsize=14)
fig.colorbar(im,ax=axs,fraction=0.02,pad=0.02,label="어텐션 비율")
fig.suptitle("학습하면 어텐션이 보는 곳이 어떻게 바뀌나?\n①② 고르게 나눔 → ③ 바로 앞 토큰을 봄 → ④ 마지막 줄이 감성 단어(지루 · 최 · 악)로 모음",fontsize=19,fontweight="bold",x=0.02,ha="left",y=0.97)
fig.text(0.02,0.045,"읽는 법: 가로 한 줄 = 쿼리 토큰 하나가 자기와 앞 토큰들의 키에 준 가중치(합 100%). 맨 왼쪽 세로 한 줄 = 1번째 토큰, 대각선 = 쿼리 토큰 자신.\n대각선 바로 왼쪽이 진하면 바로 앞 토큰을 본 것(③의 동그라미). 블록 8개 · 헤드 4개 평균",fontsize=14,fontweight="bold",color="#444")
fig.savefig(ROOT/"experiments/e8_report/e8_attention_stages.png",dpi=120,bbox_inches="tight"); print("ok")
