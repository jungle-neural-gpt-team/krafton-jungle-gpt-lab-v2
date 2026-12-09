import sys, json, torch, numpy as np
sys.path.insert(0, "src")
from model import GPTModel
from bpe import BPETokenizer
torch.manual_seed(0)
R=str(__import__("pathlib").Path.cwd())+"/"
ck=torch.load(R+"data/e8_backbone_e7best.pth",map_location="cpu",weights_only=True)
cfg=ck["config"]
sys.path.insert(0,R+"train_tune_optimized")
from finetune import prepare_for_classification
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
out={"untrained":stats(m0)[0]}
for name,f in [("pre10","data/e8_backbone_e7best.pth"),("pre138","data/e8_backbone_e7best_full.pth")]:
    c=torch.load(R+f,map_location="cpu",weights_only=True); m=GPTModel(cfg); m.load_state_dict(c["model_state_dict"]); out[name]=stats(m)[0]
c=torch.load(R+"data/e8_classifier_full.pth",map_location="cpu",weights_only=True)
m=prepare_for_classification(GPTModel(cfg),num_classes=1); m.load_state_dict(c["model_state_dict"]); out["cls138"]=stats(m)[0]
import numpy as np
for k,v in out.items():
    print(k)
    for L,d in enumerate(v): print(" ",L+1," ".join(f"{q}={np.mean(d[q]):.3f}" for q in ["prev","inrev","max","dist"]))
json.dump(out,open("experiments/e8_report/e8_attention_shift.json","w"))
