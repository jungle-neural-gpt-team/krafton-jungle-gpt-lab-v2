# 같은 리뷰를 두 번 이어 붙이면, 두 번째 리뷰의 토큰은 단서(같은 토큰)가 리뷰 길이만큼(20~60칸) 앞에 있다
import sys,torch,json,torch.nn.functional as F
sys.path.insert(0,'src');sys.path.insert(0,'train_tune_optimized')
from model import GPTModel; import e8_tune_finetune as m
ck=torch.load('data/e8_backbone_e7best_full.pth',map_location='cpu',weights_only=True); cfg=ck['config']
lm=GPTModel(cfg); lm.load_state_dict(ck['model_state_dict']); lm.eval()
tok=m.load_tokenizer()
nl=tok.encode("\n")
revs=[tok.encode(l) for l in open('data/nsmc_lm_val.txt',encoding='utf-8').read().split("\n")]
revs=[r for r in revs if 20<=len(r)<=60][:600]
def switch(model,a,f):
    for b in model.trf_blocks:
        k=b.att.mask.shape[0]
        b.att.mask.copy_((1-torch.eye(k)) if a else torch.triu(torch.ones(k,k),1))
        if hasattr(b.ff,'_h'): b.ff._h.remove(); del b.ff._h
        if f: b.ff._h=b.ff.register_forward_hook(lambda mod,i,o: torch.zeros_like(o))
res={"리뷰 수":len(revs),"평균 길이":sum(map(len,revs))/len(revs)}
for name,a,f in [("전체",0,0),("어텐션 끔",1,0),("FFN 끔",0,1)]:
    switch(lm,a,f); s1=s2=c=0
    with torch.no_grad():
        for r in revs:
            seq=torch.tensor(r+nl+r); L=len(r)
            ce=F.cross_entropy(lm(seq[None,:-1])[0],seq[1:],reduction='none')
            # 첫 리뷰: 2번째 토큰부터 L번째, 두 번째 리뷰: 같은 위치 토큰들
            s1+=ce[:L-1].sum().item(); s2+=ce[L+len(nl):].sum().item(); c+=L-1
    res[name]={"첫 번째 리뷰":s1/c,"두 번째 리뷰(같은 글)":s2/c}
    print(name,{k:round(v,2) for k,v in res[name].items()},flush=True)
json.dump(res,open('experiments/e8_report/e9_repeat.json','w'),ensure_ascii=False,indent=1)
