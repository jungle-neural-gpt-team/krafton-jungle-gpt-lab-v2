# 사전 학습 백본의 어텐션이 학습 전후로 어디를 보는지 잰다.
# 사용 (저장소 루트에서):
#   python experiments/e8_report/e8_attention_heads.py data/e8_backbone_e7best.pth e8_attention_light.json
#   python experiments/e8_report/make_e8_attention.py experiments/e8_report/e8_attention_light.json experiments/e8_report/e8_attention_heads.png
import sys, json, torch, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from model import GPTModel
from bpe import BPETokenizer
torch.manual_seed(0)
R=str(ROOT)+"/"
CKPT=sys.argv[1] if len(sys.argv)>1 else "data/e8_backbone_e7best.pth"
OUT=Path(__file__).resolve().parent/(sys.argv[2] if len(sys.argv)>2 else "e8_attention_light.json")
ck=torch.load(R+CKPT if not CKPT.startswith("/") else CKPT,map_location="cpu",weights_only=True)
cfg=ck["config"]
tok=BPETokenizer(vocab_size=1000).load(R+"data/nsmc_bpe_vocab_light.json")
val=open(R+"data/nsmc_lm_val.txt",encoding="utf-8").read()[:20000]
ids=tok.encode(val); T=128
chunks=[ids[i*T:(i+1)*T] for i in range(40)]
x=torch.tensor(chunks)
nl=torch.tensor([[1 if b"\n" in tok.id_to_token[t] else 0 for t in c] for c in chunks])
rid=torch.cumsum(nl,1)-nl  # newline token belongs to review it ends
def stats(model):
    model.eval(); W=[]
    hooks=[]
    for blk in model.trf_blocks:
        def h(mod, inp, out, blk=blk):
            _,w=blk.att(out, return_attention_weights=True); W.append(w)
        hooks.append(blk.norm1.register_forward_hook(h))
    with torch.no_grad(): model(x)
    for hk in hooks: hk.remove()
    res=[]
    i=torch.arange(T)
    dist=(i[:,None]-i[None,:]).clamp(min=0).float()
    same=(rid[:,:,None]==rid[:,None,:]).float()  # B,T,T
    for w in W:  # B,H,T,T
        prev=torch.diagonal(w,offset=-1,dim1=-2,dim2=-1).mean((0,2))
        inrev=(w*same[:,None]).sum(-1)[:,:,1:].mean((0,2))
        mx=w.max(-1).values[:,:,1:].mean((0,2))
        md=(w*dist).sum(-1)[:,:,1:].mean((0,2))
        res.append(dict(prev=prev.tolist(),inrev=inrev.tolist(),max=mx.tolist(),dist=md.tolist()))
    return res, W
torch.manual_seed(0); m0=GPTModel(cfg)
m1=GPTModel(cfg); m1.load_state_dict(ck["model_state_dict"])
s0,_=stats(m0); s1,W1=stats(m1)
# uniform baseline
i=torch.arange(T).float()
same=(rid[:,:,None]==rid[:,None,:]).float(); causal=torch.tril(torch.ones(T,T))
u=causal/causal.sum(-1,keepdim=True)
print("uniform prev", u.diagonal(-1).mean().item(), "inrev", (u*same).sum(-1)[:,1:].mean().item(), "dist", (u*(i[:,None]-i[None,:]).clamp(min=0)).sum(-1)[1:].mean().item())
for name,s in [("before",s0),("after",s1)]:
    for L,d in enumerate(s):
        print(name,L+1," ".join(f"h{h+1}:p{d['prev'][h]:.2f}/r{d['inrev'][h]:.2f}/m{d['max'][h]:.2f}/d{d['dist'][h]:.0f}" for h in range(len(d['prev']))))
json.dump({"before":s0,"after":s1,"cfg":cfg,"ckpt":CKPT},open(OUT,"w"))
print("저장:", OUT)
