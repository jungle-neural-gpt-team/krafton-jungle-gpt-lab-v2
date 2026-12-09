# 셀프 어텐션과 트랜스포머 블록은 언제 쓸모 있어지나? : 키-값 찾기(associative recall) 실험
#
# 문제: "a 3 f 7 k 1 ... | f" 처럼 (키, 값) 짝을 N개 늘어놓고 마지막에 키 하나를 물으면, 그 키의 값을 맞힌다.
#   - 답(값)은 지금 토큰(물어본 키)만으로는 절대 알 수 없다 → FFN만으로는 찍기(1/값 개수)
#   - 답의 위치가 시퀀스마다 다르다 → "바로 앞"이 아니라 "물어본 키와 같은 키가 있던 곳"을 찾아야 한다 (Q · K 일치)
#
# 비교하는 모델 (모두 차원 128, 블록 2, 헤드 4, 파라미터를 최대한 맞춤)
#   ffn_only     : 블록에서 어텐션을 자기 자신만 보게 막음 (FFN + 숏컷만 일함)
#   attn_noshort : 어텐션 + FFN, 숏컷 없음
#   transformer  : 어텐션 + FFN + 숏컷 (우리 GPT 블록과 같은 Pre-LN 구조)
#   gru          : 같은 크기의 GRU 2층 (RNN 비교)
# 바꾸는 것: 짝 개수 N (8, 32 → 시퀀스 길이 18, 66), 학습 시퀀스 수 (1천, 1만, 10만)
#
# Kaggle에서: GPU(T4) 켜고 이 파일을 셀에 붙여 넣거나 업로드 후 `!python kv_recall_kaggle.py`
# v2: 시드 1, 2를 추가로 돌리고(시드 0은 v1), 정답까지의 거리별 정답률 · 정답 칸 참조 비율을 남긴다.
# 문제 A(답이 늘 16칸 앞, 위치로 찾기)도 같은 모델들로 돌려, 문제 B(키-값, 내용으로 찾기)와 숏컷 필요 여부를 비교한다.
# attn_short_noffn: 어텐션 + 숏컷, FFN 없음 → 트랜스포머 블록에서 FFN의 몫을 따로 본다.
# 결과: kv_recall_v2_results.json  (T4 기준 약 1시간, 그림은 따로 그림)
import json, math, time, torch, torch.nn as nn, torch.nn.functional as F

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
NK, NV = 32, 32                      # 키 32종, 값 32종
SEP = NK + NV                        # 구분 토큰
V = NK + NV + 1
D, H, L = 128, 4, 2
STEPS, BS, LR = 3000, 256, 1e-3
EVAL_N = 2000


def make(n, npairs, g):
    keys = torch.stack([torch.randperm(NK, generator=g)[:npairs] for _ in range(n)])       # 시퀀스 안에서 키는 서로 다름
    vals = torch.randint(0, NV, (n, npairs), generator=g) + NK
    q_idx = torch.randint(0, npairs, (n,), generator=g)
    x = torch.empty(n, 2 * npairs + 2, dtype=torch.long)
    x[:, 0:2 * npairs:2] = keys
    x[:, 1:2 * npairs:2] = vals
    x[:, -2] = SEP
    x[:, -1] = keys[torch.arange(n), q_idx]
    y = vals[torch.arange(n), q_idx]
    return x, y, q_idx


class MHA(nn.Module):
    def __init__(self, T, self_only=False):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D, bias=False); self.o = nn.Linear(D, D)
        m = torch.ones(T, T).tril()
        if self_only: m = torch.eye(T)
        self.register_buffer("m", m.bool())
        self.last = None

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(D // H)
        s = s.masked_fill(~self.m[:T, :T], float("-inf"))
        w = s.softmax(-1); self.last = w.detach()
        return self.o((w @ v).transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, T, self_only, shortcut, use_ff=True):
        super().__init__()
        self.use_ff = use_ff
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.att = MHA(T, self_only)
        self.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
        self.sc = shortcut

    def forward(self, x):
        a = self.att(self.n1(x)); x = x + a if self.sc else a
        if not self.use_ff: return x
        f = self.ff(self.n2(x)); x = x + f if self.sc else f
        return x


class Net(nn.Module):
    def __init__(self, kind, T):
        super().__init__()
        self.kind = kind
        self.tok = nn.Embedding(V, D); self.pos = nn.Embedding(T, D)
        if kind == "gru":
            self.rnn = nn.GRU(D, D, num_layers=L, batch_first=True)
        else:
            self.blocks = nn.ModuleList([Block(T, kind == "ffn_only", kind != "attn_noshort", kind != "attn_short_noffn") for _ in range(L)])
        self.norm = nn.LayerNorm(D); self.head = nn.Linear(D, V)

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        if self.kind == "gru":
            h = self.rnn(h)[0]
        else:
            for b in self.blocks: h = b(h)
        return self.head(self.norm(h[:, -1]))          # 마지막 위치(물어본 키)에서 값을 맞힘


BUCKETS = [(1, 8), (9, 16), (17, 32), (33, 64)]      # 마지막 위치(물은 키)에서 정답 값까지 몇 칸 앞인가


DBACK_T, DBACK_D = 64, 16


def make_dback(n, g):
    # 문제 A: 무작위 토큰 64개, 마지막 위치에서 "16칸 앞 토큰"을 맞힌다 (답의 위치가 늘 같음)
    x = torch.randint(0, NK, (n, DBACK_T), generator=g)
    return x, x[:, DBACK_T - 1 - DBACK_D]


def run(kind, npairs, ntrain, seed, task="kv"):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(100 + seed)
    if task == "kv":
        xtr, ytr, _ = make(ntrain, npairs, g)
        xte, yte, qte = make(EVAL_N, npairs, torch.Generator().manual_seed(999))
    else:
        xtr, ytr = make_dback(ntrain, g)
        xte, yte = make_dback(EVAL_N, torch.Generator().manual_seed(999))
        qte = torch.full((EVAL_N,), (DBACK_T - 2 - DBACK_D) // 2)   # 2*q+1 = 정답 위치(47)가 되도록
    xtr, ytr, xte, yte, qte = xtr.to(dev), ytr.to(dev), xte.to(dev), yte.to(dev), qte.to(dev)
    T = xtr.shape[1]
    m = Net(kind, T).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    t0 = time.time()
    for step in range(STEPS):
        idx = torch.randint(0, ntrain, (BS,), device=dev)
        loss = F.cross_entropy(m(xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        tracc = (m(xtr[:EVAL_N]).argmax(-1) == ytr[:EVAL_N]).float().mean().item()
        correct = (m(xte).argmax(-1) == yte).float()          # 이 호출이 test 기준 어텐션 기록을 남김
        dist = (T - 1) - (2 * qte + 1)                        # 정답 값까지의 거리
        att_ans = None
        if kind in ("transformer", "attn_noshort", "attn_short_noffn"):
            w = m.blocks[-1].att.last[:, :, -1, :]            # B, H, T
            tgt = (2 * qte + 1).view(-1, 1, 1).expand(-1, w.shape[1], 1)
            att_ans = w.gather(2, tgt).squeeze(-1).max(-1).values   # 헤드 중 최댓값, B
        by = {}
        for lo, hi in BUCKETS:
            sel = (dist >= lo) & (dist <= hi)
            if sel.sum() == 0: continue
            by[f"{lo}-{hi}"] = dict(n=int(sel.sum()), acc=correct[sel].mean().item(),
                                   att_on_answer=None if att_ans is None else att_ans[sel].mean().item())
    r = dict(task=task, kind=kind, npairs=npairs, ntrain=ntrain, seed=seed, test_acc=correct.mean().item(), train_acc=tracc,
             att_on_answer=None if att_ans is None else att_ans.mean().item(), by_distance=by, sec=round(time.time() - t0, 1))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "by_distance"}, flush=True)
    for k, v in by.items():
        print("   ", k, "칸 앞:", round(v["acc"], 3), "" if v["att_on_answer"] is None else round(v["att_on_answer"], 3), flush=True)
    return r


if __name__ == "__main__":
    results = []
    for seed in [0, 1, 2]:                                  # 문제 A: 답이 늘 16칸 앞
        for ntrain in [1000, 10000]:
            for kind in ["attn_noshort", "attn_short_noffn", "transformer", "gru"]:
                results.append(run(kind, 0, ntrain, seed, task="dback16"))
                json.dump(results, open("kv_recall_v2_results.json", "w"), ensure_ascii=False, indent=1)
    for seed in [1, 2]:                                     # 문제 B: 키-값 찾기 (시드 0은 v1)
        for npairs in [8, 32]:
            for ntrain in [10000, 100000]:
                for kind in ["ffn_only", "attn_noshort", "attn_short_noffn", "transformer", "gru"]:
                    results.append(run(kind, npairs, ntrain, seed))
                    json.dump(results, open("kv_recall_v2_results.json", "w"), ensure_ascii=False, indent=1)
    print("저장: /kaggle/working/kv_recall_v2_results.json")
