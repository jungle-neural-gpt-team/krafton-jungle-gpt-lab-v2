import sys,torch,numpy as np,json
sys.path.insert(0,'src');sys.path.insert(0,'train_tune_optimized')
from model import GPTModel; import e8_tune_finetune as m
cfg=m.BACKBONES['e7best'];tok=m.load_tokenizer()
val=open('data/nsmc_lm_val.txt',encoding='utf-8').read()[:60000]
ids=tok.encode(val); N=80
X=torch.tensor([ids[i*129:i*129+128] for i in range(N)]); Y=torch.tensor([ids[i*129+1:i*129+129] for i in range(N)])
g=GPTModel(cfg); g.load_state_dict(torch.load('data/e8_backbone_e7best_full.pth',map_location='cpu',weights_only=True)['model_state_dict']); g.eval()
out=[];hs=[]
for b in g.trf_blocks:
    def h(mod,i,o,b=b): _,w=b.att(o,return_attention_weights=True); out.append(w)
    hs.append(b.norm1.register_forward_hook(h))
with torch.no_grad(): g(X)
dec={i:tok.decode([i]) for i in set(Y.flatten().tolist())}
start=torch.tensor([[dec[t].startswith(' ') or dec[t].startswith('\n') for t in row] for row in Y.tolist()])
T=128; i=torch.arange(T); D=(i[:,None]-i[None,:]).clamp(min=0).float()
pos=torch.arange(T)>=16   # 앞 글자가 16개 이상인 위치만
res={}
for name,mask in [('이어 가는 조각',~start),('새 단어 첫 조각',start)]:
    sel=mask & pos[None,:]
    r=[]
    for bi,w in enumerate(out):
        a=w.mean(1)                       # B,T,T (헤드 평균)
        d1=a.diagonal(offset=-1,dim1=1,dim2=2)  # B,T-1 : 위치 t가 t-1에 준 비율
        d1=torch.cat([torch.zeros(N,1),d1],1)
        far=(a*(D[None]>=4)).sum(-1)      # 4칸 이상 앞에 준 비율
        md=(a*D[None]).sum(-1)            # 평균 거리
        r.append(dict(d1=d1[sel].mean().item(),far=far[sel].mean().item(),dist=md[sel].mean().item()))
    res[name]=dict(n=int(sel.sum()),blocks=r,avg={k:float(np.mean([x[k] for x in r])) for k in ['d1','far','dist']})
json.dump(res,open('/home/claude/rd2/wordstart.json','w'),ensure_ascii=False,indent=1)
for k,v in res.items():
    print(k,v['n'],{a:round(b,3) for a,b in v['avg'].items()}, '블록1 d1',round(v['blocks'][0]['d1'],3), '블록별 dist',[round(x['dist'],1) for x in v['blocks']])
