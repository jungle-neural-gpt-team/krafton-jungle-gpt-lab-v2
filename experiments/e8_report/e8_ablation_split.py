# 어텐션/FFN 끄기를 "단어를 이어 가는 조각"과 "새 단어의 첫 조각"으로 나눠 잰다 (138만 자 최종 백본)
import sys,torch,json,torch.nn.functional as F
sys.path.insert(0,'src');sys.path.insert(0,'train_tune_optimized')
from model import GPTModel; import e8_tune_finetune as m
ck=torch.load('data/e8_backbone_e7best_full.pth',map_location='cpu',weights_only=True); cfg=ck['config']
lm=GPTModel(cfg); lm.load_state_dict(ck['model_state_dict']); lm.eval()
tok=m.load_tokenizer(); T=cfg['context_length']
ids=tok.encode(open('data/nsmc_lm_val.txt',encoding='utf-8').read()[:80000]); n=(len(ids)-1)//T
x=torch.tensor(ids[:n*T]).view(n,T); y=torch.tensor(ids[1:n*T+1]).view(n,T)
dec={i:tok.decode([i]) for i in set(y.flatten().tolist())}
start=torch.tensor([[dec[t][:1] in (' ','\n') for t in r] for r in y.tolist()])
def switch(model,a,f):
    for b in model.trf_blocks:
        k=b.att.mask.shape[0]
        b.att.mask.copy_((1-torch.eye(k)) if a else torch.triu(torch.ones(k,k),1))
        if hasattr(b.ff,'_h'): b.ff._h.remove(); del b.ff._h
        if f: b.ff._h=b.ff.register_forward_hook(lambda mod,i,o: torch.zeros_like(o))
res={}
for name,a,f in [("전체",0,0),("어텐션 끔",1,0),("FFN 끔",0,1),("둘 다 끔",1,1)]:
    switch(lm,a,f)
    with torch.no_grad():
        ce=torch.cat([F.cross_entropy(lm(x[i:i+16]).flatten(0,1),y[i:i+16].flatten(),reduction='none') for i in range(0,n,16)]).view(n,T)
    res[name]={"이어 가는 조각":ce[~start].mean().item(),"새 단어 첫 조각":ce[start].mean().item(),"전체":ce.mean().item()}
    print(name,{k:round(v,3) for k,v in res[name].items()},flush=True)
res["n"]={"이어 가는 조각":int((~start).sum()),"새 단어 첫 조각":int(start.sum())}
json.dump(res,open('/home/claude/rd2/abl_split.json','w'),ensure_ascii=False,indent=1); print(res["n"])
