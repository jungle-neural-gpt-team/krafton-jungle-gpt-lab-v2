# 답이 d칸 앞에 있는 데이터: 어텐션은 가까운 곳이 아니라 답이 있는 곳을 보나? 글의 양(시퀀스 수)이 적으면?
import sys,torch,torch.nn.functional as F,numpy as np,json,time
sys.path.insert(0,'src'); from model import GPTModel
V,T=16,64
cfg={"vocab_size":V,"context_length":T,"emb_dim":64,"n_heads":4,"n_layers":2,"drop_rate":0.0,"qkv_bias":False}
def make(n,g): return torch.randint(0,V,(n,T),generator=g)
def attn(model,x):
    out=[];hs=[]
    for b in model.trf_blocks:
        def h(mod,i,o,b=b): _,w=b.att(o,return_attention_weights=True); out.append(w)
        hs.append(b.norm1.register_forward_hook(h))
    with torch.no_grad(): model(x)
    for k in hs:k.remove()
    return out
res={}
for d in [1,4,16]:
  for n in [300,20000]:
    torch.manual_seed(0); g=torch.Generator().manual_seed(1)
    tr=make(n,g); te=make(500,torch.Generator().manual_seed(2))
    m=GPTModel(cfg); opt=torch.optim.AdamW(m.parameters(),lr=3e-3,weight_decay=0.01)
    t0=time.time()
    for step in range(2000):
        idx=torch.randint(0,n,(64,)); x=tr[idx]
        lg=m(x)[:,d:,:]; y=x[:,:-d]
        loss=F.cross_entropy(lg.reshape(-1,V),y.reshape(-1)); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        acc=(m(te)[:,d:,:].argmax(-1)==te[:,:-d]).float().mean().item()
        tracc=(m(tr[:500])[:,d:,:].argmax(-1)==tr[:500][:,:-d]).float().mean().item()
    ws=attn(m,te[:200]); i=torch.arange(T); D=i[:,None]-i[None,:]
    prof=[]
    for w in ws:
        a=w.mean(0) # H,T,T
        prof.append([[a[h][(D==k)].mean().item() for k in range(0,21)] for h in range(4)])
    res[f"d{d}_n{n}"]={"acc":acc,"train_acc":tracc,"prof":prof}
    best=max((prof[l][h][d],l,h) for l in range(2) for h in range(4))
    print(f"d={d} n={n}: test {acc:.3f} train {tracc:.3f}  가장 d칸을 많이 보는 헤드 블록{best[1]+1}헤드{best[2]+1} {best[0]:.2f}  ({time.time()-t0:.0f}s)",flush=True)
json.dump(res,open('experiments/e8_report/e8_dback.json','w'))
