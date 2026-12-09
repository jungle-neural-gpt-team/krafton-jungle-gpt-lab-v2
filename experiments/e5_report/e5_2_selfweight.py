# 숏컷이 없으면 어텐션이 자기 자신에게 비율을 더 주나? Day 5-2 저장 모델(e5_2_none_s0.pt, e5_2_res_ln_s0.pt)로 재기만 한다. 저장소 루트에서 실행
import sys,torch,torch.nn as nn,numpy as np
sys.path.insert(0,'src'); sys.path.insert(0,'train_tune_optimized')
from attention import MultiHeadAttention
from model import LayerNorm
import e8_tune_finetune as m
D,H,V,CTX=128,16,1000,128
class Net(nn.Module):
    def __init__(s,arch):
        super().__init__(); s.arch=arch
        s.tok=nn.Embedding(V,D); s.pos=nn.Embedding(CTX,D); s.drop=nn.Dropout(0.1)
        s.norm=LayerNorm(D) if arch=="res_ln" else nn.Identity()
        s.mix=MultiHeadAttention(D,D,CTX,0.1,num_heads=H,qkv_bias=False); s.drop_mix=nn.Dropout(0.1)
        s.final_norm=LayerNorm(D); s.head=nn.Linear(D,V,bias=False)
P="experiments/e5_report/"
tok=m.load_tokenizer()
val=open('data/nsmc_lm_val.txt',encoding='utf-8').read()[:30000]
ids=tok.encode(val); X=torch.tensor([ids[i*128:(i+1)*128] for i in range(40)])
out={}
for arch in ["none","res_ln"]:
    n=Net(arch); n.load_state_dict(torch.load(P+f"e5_2_{arch}_s0.pt",map_location="cpu")); n.eval()
    with torch.no_grad():
        h0=n.tok(X)+n.pos(torch.arange(128)); _,w=n.mix(n.norm(h0),return_attention_weights=True)
    diag=torch.diagonal(w.mean(1),dim1=-2,dim2=-1).mean(0).numpy()  # (T,)
    out[arch]=diag
uni=1/(np.arange(128)+1)
for lo,hi in [(0,1),(1,4),(4,16),(16,64),(64,128)]:
    print(f"앞 토큰 {lo}~{hi-1}개: 숏컷없음 {out['none'][lo:hi].mean():.3f}  숏컷있음 {out['res_ln'][lo:hi].mean():.3f}  고르게 {uni[lo:hi].mean():.3f}")
print("전체(1~127)",out['none'][1:].mean(),out['res_ln'][1:].mean(),uni[1:].mean())
np.save(P+'e5_2_selfweight.npy',np.stack([out['none'],out['res_ln'],uni]))
