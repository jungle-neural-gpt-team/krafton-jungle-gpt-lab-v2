# 데이터 분포: (1) 글 하나의 길이(토큰), (2) 맞혀야 할 토큰이 같은 입력 시퀀스(128칸)에서 마지막으로 나온 곳이 몇 칸 앞인가
import sys,json,numpy as np; sys.path.insert(0,'src')
from bpe_fast import FastBPETokenizer
T=128
C={'한국어 리뷰':(open('data/nsmc_lm_train.txt',encoding='utf-8').read(),'\n'),
   '영어 희곡':(open('/home/claude/en/shakespeare.txt',encoding='utf-8').read(),'\n\n')}
res={}
for name,(txt,sep) in C.items():
    tok=FastBPETokenizer(vocab_size=1000); tok.train(txt)
    docs=[d for d in txt.split(sep) if d.strip()]
    rng=np.random.default_rng(0); pick=rng.choice(len(docs),min(5000,len(docs)),replace=False)
    lens=[len(tok.encode(docs[i])) for i in pick]
    ids=tok.encode(txt[:400000]); n=(len(ids)-1)//T
    x=np.array(ids[:n*T]).reshape(n,T); y=np.array(ids[1:n*T+1]).reshape(n,T)
    B=[(1,2),(3,8),(9,32),(33,127)]; cnt=np.zeros(len(B)+1)
    for i in range(n):
        last={}
        for t in range(T):
            last[x[i,t]]=t
            j=last.get(y[i,t])
            if j is None: cnt[-1]+=1
            else:
                d=t-j+1
                for b,(lo,hi) in enumerate(B):
                    if lo<=d<=hi: cnt[b]+=1; break
    res[name]={"lens":lens,"dist":(cnt/cnt.sum()).tolist(),"median_len":float(np.median(lens)),
               "pct_le_32":float(np.mean(np.array(lens)<=32))}
    print(name,"글 길이 중앙값",np.median(lens),"32토큰 이하",round(np.mean(np.array(lens)<=32),3),"거리",np.round(cnt/cnt.sum(),3),flush=True)
json.dump(res,open('/home/claude/dist/dist.json','w'),ensure_ascii=False)
