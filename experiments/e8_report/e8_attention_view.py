# 최종 분류기가 판정할 때 마지막 위치가 리뷰의 어디를 봤는지 색으로 표시한다. 새 학습 없음.
# 마지막 진짜 토큰 위치의 어텐션 가중치(블록 8개 · 헤드 4개 평균)를 글자 조각 단위로 합쳐 칠한다.
# 그림 3장:
#   e8_attention_view.png        직접 고른 리뷰 6개
#   e8_attention_view_range.png  test 리뷰에서 판정 확신도(긍정 99% ~ 부정 99%)가 고르게 퍼지도록 고른 8개
#   e8_attention_matrix.png      리뷰 하나의 어텐션 표 전체(모든 위치 × 모든 위치). 마지막 줄이 분류에 쓰인다
import sys, json, torch, matplotlib
from pathlib import Path
ROOT = Path.cwd(); sys.path.insert(0, str(ROOT/"src")); sys.path.insert(0, str(ROOT/"train_tune_optimized"))
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from model import GPTModel
from finetune import prepare_for_classification
import e8_tune_finetune as m
fs=[f for f in fm.findSystemFonts() if any(k in f for k in ("AppleSDGothic","AppleGothic","NotoSansCJK","NanumGothic"))]
for f in fs: fm.fontManager.addfont(f)
FONT=fm.FontProperties(fname=fs[0]).get_name() if fs else "DejaVu Sans"
plt.rcParams["font.family"]=FONT; plt.rcParams["axes.unicode_minus"]=False
CK = sys.argv[1] if len(sys.argv)>1 else "data/e8_classifier_full.pth"
HERE = ROOT/"experiments/e8_report"
c=torch.load(ROOT/CK,map_location="cpu",weights_only=True); cc=c["config"]
model=prepare_for_classification(GPTModel(m.BACKBONES[cc["backbone"]]),num_classes=1); model.load_state_dict(c["model_state_dict"]); model.eval()
tok=m.load_tokenizer()

def run(text):
    """반환: 글자 조각 [(글자, 마지막 위치가 준 비율)], 긍정 확률, 조각별 어텐션 표 (조각 × 조각)"""
    ids=tok.encode(text); x=torch.tensor([ids]); W=[]; hs=[]
    for b in model.trf_blocks:
        def h(mod,i,o,b=b):
            _,w=b.att(o,return_attention_weights=True); W.append(w[0])   # (H,T,T)
        hs.append(b.norm1.register_forward_hook(h))
    with torch.no_grad(): z=model(x)[0,-1,0].item()
    for k in hs: k.remove()
    A=torch.stack(W).mean((0,1))   # (T,T) 블록 · 헤드 평균
    # 바이트 조각을 글자 단위로 합치기: 열(본 곳)은 더하고, 행(보는 쪽)은 글자의 마지막 바이트 위치를 쓴다
    groups=[]; buf=b""; cur=[]
    for i,t in enumerate(ids):
        buf+=tok.id_to_token[t]; cur.append(i)
        try: txt=buf.decode("utf-8"); groups.append((txt,cur)); buf=b""; cur=[]
        except UnicodeDecodeError: pass
    M=torch.stack([torch.stack([A[g[-1],h].sum() for _,h in groups]) for _,g in groups])
    pieces=[(txt,M[-1,j].item()) for j,(txt,_) in enumerate(groups)]
    return pieces, torch.sigmoid(torch.tensor(z)).item(), M, [t for t,_ in groups]

def draw(rows, out, title, sub, truth=None):
    n=len(rows)
    fig=plt.figure(figsize=(18,1.45*n+1.4)); ax=fig.add_axes([0,0,1,1]); ax.axis("off")
    ax.set_xlim(0,1); ax.set_ylim(0,n+1)
    ax.text(0.01,n+0.66,title,fontsize=18,fontweight="bold",va="center")
    ax.text(0.01,n+0.3,sub,fontsize=12.5,color="#555",va="center")
    cmap=plt.get_cmap("Reds"); rend=fig.canvas.get_renderer()
    for r,text in enumerate(rows):
        pieces,p,_,_=run(text); y=n-r-0.15
        mx=max(w for _,w in pieces)
        lab=f"긍정 {p*100:.0f}%" if p>=0.5 else f"부정 {(1-p)*100:.0f}%"
        ax.text(0.01,y,lab,fontsize=15,fontweight="bold",color="#2a6fdb" if p>=0.5 else "#c5221f",va="center")
        if truth is not None:
            ok=(p>=0.5)==(truth[r]==1)
            ax.text(0.01,y-0.36,("정답 긍정" if truth[r]==1 else "정답 부정")+(" · 맞음" if ok else " · 틀림"),
                    fontsize=11.5,color="#555" if ok else "#c5221f",va="center")
        xpos=0.115
        top=sorted(range(len(pieces)),key=lambda j:-pieces[j][1])[:3]   # 가장 많이 본 3곳만 숫자 표시
        lastx=-1; lev=0
        for j,(txt,w) in enumerate(pieces):
            t=ax.text(xpos,y,txt,fontsize=18,va="center",bbox=dict(boxstyle="square,pad=0.15",fc=cmap(0.06+0.8*w/mx),ec="none"))
            bb=t.get_window_extent(renderer=rend).transformed(ax.transData.inverted())
            cx=(bb.x0+bb.x1)/2
            if j in top:
                lev = 1-lev if cx-lastx<0.035 else 0   # 옆 숫자와 겹치면 한 줄 아래로
                lastx=cx
            if j in top: ax.text(cx,y-0.4-0.24*lev,f"{w*100:.0f}%",fontsize=14,fontweight="bold",ha="center",va="center",color="#a50f15")
            xpos=bb.x1+0.002
    fig.savefig(out,dpi=140,bbox_inches="tight"); plt.close(fig); print("저장:",out)

SUB="판정은 리뷰의 마지막 글자 위치에서 내린다. 그 위치가 앞의 각 글자에 준 어텐션 비율(합 100%, 블록 8개 · 헤드 4개 평균). 진할수록 많이 봄, 숫자는 가장 많이 본 3곳"

# 1) 직접 고른 리뷰
REVIEWS=["배우들 연기는 좋은데 스토리가 너무 지루하고 최악이었다",
 "기대 안 했는데 생각보다 재밌네요 강추",
 "이 영화는 재미없지는 않았다",
 "시간 아깝다 돈 아깝다",
 "처음엔 지루했지만 결말이 감동적이라 눈물났다",
 "연출도 별로고 배우도 별로인데 음악 하나는 최고"]
draw(REVIEWS, HERE/"e8_attention_view.png", "분류기가 판정할 때 리뷰의 어디를 보나? (최종 분류기 80.3%)", SUB)

# 2) test 리뷰에서 확신도가 고르게 퍼지게 고르기 (길이 12~38자, 앞쪽 3,000개에서)
te=[json.loads(l) for l in open(ROOT/"data/nsmc_sentiment_test.jsonl",encoding="utf-8")][:3000]
cand=[d for d in te if 12<=len(d["text"])<=38 and d["text"].count(" ")>=2]
scored=[]
for d in cand:
    ids=tok.encode(d["text"])
    with torch.no_grad(): p=torch.sigmoid(model(torch.tensor([ids]))[0,-1,0]).item()
    scored.append((p,d))
targets=[0.99,0.9,0.75,0.6,0.4,0.25,0.1,0.01]
picked=[]
for tg in targets:
    best=min((s for s in scored if s[1] not in [q[1] for q in picked]), key=lambda s:abs(s[0]-tg))
    picked.append(best)
draw([d["text"] for _,d in picked], HERE/"e8_attention_view_range.png",
     "확신이 강할 때와 애매할 때, 분류기는 어디를 보나? (test 리뷰, 긍정 99% → 부정 99% 순)",
     SUB, truth=[d["label"] for _,d in picked])
json.dump([{"p_pos":round(p,4),**d} for p,d in picked], open(HERE/"e8_attention_view_range.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)

# 3) 리뷰 하나의 어텐션 표 전체
text=REVIEWS[0]; pieces,p,M,labels=run(text)
T=len(labels)
fig,ax=plt.subplots(figsize=(12,10.5))
Mn=M.numpy().copy()
for i in range(T): Mn[i,i+1:]=float("nan")   # 뒤쪽은 가려져 있음(인과 마스크)
im=ax.imshow(Mn,cmap="Reds",vmin=0,vmax=max(0.25,float(M[-1].max())))
ax.set_xticks(range(T)); ax.set_xticklabels(labels,fontsize=13)
ax.set_yticks(range(T)); ax.set_yticklabels(labels,fontsize=13)
ax.add_patch(plt.Rectangle((-0.5,T-1.5),T,1,fill=False,ec="#2a6fdb",lw=3))
for j in range(T):
    if M[-1,j]>=0.05: ax.text(j,T-1,f"{M[-1,j]*100:.0f}",ha="center",va="center",fontsize=11,color="white" if M[-1,j]>0.15 else "#333",fontweight="bold")
ax.set_xlabel("본 곳 (키)",fontsize=14); ax.set_ylabel("보는 쪽 (쿼리)",fontsize=14)
ax.set_title("어텐션 표 전체 중 분류에 쓰이는 것은 어디인가? → 마지막 줄(파란 테두리) 하나",loc="left",fontsize=16,fontweight="bold")
fig.text(0.02,0.0,f"리뷰: \"{text}\"  (판정 부정 {(1-p)*100:.0f}%). 칸 = softmax(Q·K^T / √d) 값, 블록 8개 · 헤드 4개 평균, 한 줄의 합 = 100%. 오른쪽 위는 인과 마스크로 가려짐",fontsize=11,color="#555")
fig.text(0.02,-0.03,"앞쪽 줄들은 주로 바로 앞 글자를 보지만(대각선), 마지막 줄은 '지루 · 최 · 악'처럼 감성 단어로 모아 본다. '좋은'은 거의 보지 않는다",fontsize=12,color="#333")
fig.colorbar(im,ax=ax,fraction=0.04,pad=0.02,label="어텐션 비율")
fig.savefig(HERE/"e8_attention_matrix.png",dpi=140,bbox_inches="tight"); print("저장: matrix")
