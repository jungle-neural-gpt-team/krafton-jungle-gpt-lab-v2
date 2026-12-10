# 실제 리뷰 글에서 "단서가 멀리 있는" 경우: 맞혀야 할 토큰이 같은 창(128칸) 안에서 8칸 이상 앞에 이미 나왔던 경우
import sys,torch,json,torch.nn.functional as F
sys.path.insert(0,'src');sys.path.insert(0,'train_tune_optimized')
from model import GPTModel; import e8_tune_finetune as m
ck=torch.load('data/e8_backbone_e7best_full.pth',map_location='cpu',weights_only=True); cfg=ck['config']
lm=GPTModel(cfg); lm.load_state_dict(ck['model_state_dict']); lm.eval()
tok=m.load_tokenizer(); T=cfg['context_length']
ids=tok.encode(open('data/nsmc_lm_val.txt',encoding='utf-8').read()[:80000]); n=(len(ids)-1)//T
x=torch.tensor(ids[:n*T]).view(n,T); y=torch.tensor(ids[1:n*T+1]).view(n,T)
dec={i:tok.decode([i]) for i in set(ids)}
start=torch.tensor([[dec[t][:1] in (' ','\n') for t in r] for r in y.tolist()])
far=torch.zeros(n,T,dtype=torch.bool); near=torch.zeros(n,T,dtype=torch.bool)
for i in range(n):
    xs=x[i].tolist()
    for t in range(T):
        tg=y[i,t].item()
        if tg in xs[max(0,t-7):t+1]: near[i,t]=True
        elif tg in xs[:max(0,t-7)]: far[i,t]=True
first=~far&~near
def switch(model,a,f):
    for b in model.trf_blocks:
        k=b.att.mask.shape[0]
        b.att.mask.copy_((1-torch.eye(k)) if a else torch.triu(torch.ones(k,k),1))
        if hasattr(b.ff,'_h'): b.ff._h.remove(); del b.ff._h
        if f: b.ff._h=b.ff.register_forward_hook(lambda mod,i,o: torch.zeros_like(o))
groups={"새 단어 · 8칸 이상 앞에 나옴":start&far,"새 단어 · 처음 나옴":start&first,
        "이어 가는 조각 · 8칸 이상 앞에 나옴":~start&far,"이어 가는 조각 · 처음 나옴":~start&first}
res={"n":{k:int(v.sum()) for k,v in groups.items()}}; print(res["n"])
for name,a,f in [("전체",0,0),("어텐션 끔",1,0),("FFN 끔",0,1)]:
    switch(lm,a,f)
    with torch.no_grad():
        ce=torch.cat([F.cross_entropy(lm(x[i:i+16]).flatten(0,1),y[i:i+16].flatten(),reduction='none') for i in range(0,n,16)]).view(n,T)
    res[name]={k:ce[v].mean().item() for k,v in groups.items()}
    print(name,{k:round(v,2) for k,v in res[name].items()},flush=True)
for k in groups:
    da=res["어텐션 끔"][k]-res["전체"][k]; df=res["FFN 끔"][k]-res["전체"][k]
    res.setdefault("어텐션 몫",{})[k]=da/(da+df)
print({k:round(v,2) for k,v in res["어텐션 몫"].items()})
json.dump(res,open('experiments/e8_report/e9_farclue.json','w'),ensure_ascii=False,indent=1)
