# 합성 데이터(답이 늘 d칸 앞)에서 어텐션/FFN 끄기: 정답률이 얼마나 떨어지나
import sys,torch,torch.nn.functional as F,json,time
sys.path.insert(0,'src'); from model import GPTModel
V,T=16,64
cfg={"vocab_size":V,"context_length":T,"emb_dim":64,"n_heads":4,"n_layers":2,"drop_rate":0.0,"qkv_bias":False}
def make(n,g): return torch.randint(0,V,(n,T),generator=g)
def switch(model,a,f):
    for b in model.trf_blocks:
        k=b.att.mask.shape[0]
        b.att.mask.copy_((1-torch.eye(k)) if a else torch.triu(torch.ones(k,k),1))
        if hasattr(b.ff,'_h'): b.ff._h.remove(); del b.ff._h
        if f: b.ff._h=b.ff.register_forward_hook(lambda mod,i,o: torch.zeros_like(o))
res={}
for d in [1,4,16]:
    torch.manual_seed(0); g=torch.Generator().manual_seed(1)
    tr=make(300,g); te=make(500,torch.Generator().manual_seed(2))
    m=GPTModel(cfg); opt=torch.optim.AdamW(m.parameters(),lr=3e-3,weight_decay=0.01)
    for step in range(2000):
        x=tr[torch.randint(0,300,(64,))]; lg=m(x)[:,d:,:]
        loss=F.cross_entropy(lg.reshape(-1,V),x[:,:-d].reshape(-1)); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); r={}
    for name,a,f in [("전체",0,0),("어텐션 끔",1,0),("FFN 끔",0,1),("둘 다 끔",1,1)]:
        switch(m,a,f)
        with torch.no_grad(): r[name]=(m(te)[:,d:,:].argmax(-1)==te[:,:-d]).float().mean().item()
    switch(m,0,0); res[f"d{d}"]=r; print(d,{k:round(v,3) for k,v in r.items()},flush=True)
json.dump(res,open('/home/claude/rd2/dback_abl.json','w'),ensure_ascii=False,indent=1)
