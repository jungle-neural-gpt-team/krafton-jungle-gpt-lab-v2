# -*- coding: utf-8 -*-
"""
E4-2: 같은 비용으로 더 좋은 모델을 만들려면 무엇을 바꿔야 할까?

  1부 크기(비용이 드는 손잡이): emb_dim 32 / 64 / 128 / 192 / 256, 헤드 4 고정
  2부 헤드 수(비용이 안 드는 손잡이): emb_dim 128 고정, 헤드 1 / 2 / 4 / 8 / 16
  3부 K·V 공유(메모리 비용을 줄이는 손잡이): emb_dim 128, 쿼리 헤드 4, K·V 헤드 4 / 2 / 1

과제 GPTModel(model.py)은 Day 6 TODO라서, 실험용 미니 GPT를 만든다.
  BPE(Day 2) + GPTDatasetV1(Day 3) + MultiHeadAttention(Day 5, src/attention.py 그대로)
  기본 모델 = 토큰·위치 임베딩 -> 직접 짠 MultiHeadAttention 1개 -> 출력층 (블록·층 쌓기 없음)
  (--arch block: LayerNorm·피드포워드·잔차 블록 2층, 참고용)
기준값은 configs.py의 LIGHT 설정(vocab 1,000 / context 128(E2 결과로 64→128) / stride = context / emb 128 / 헤드 4 /
drop 0.1 / batch 8 / lr 3e-4 / weight decay 0.1 / grad clip 1.0).

실행 예:
  python experiments/e4_2_heads.py --part 2 --seeds 0 1 2
  python experiments/e4_2_heads.py --part all --seeds 0          # 경향만 빠르게
결과: experiments/e4_2_report/e4_2_results.json (실행마다 이어서 저장)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(ROOT / "optimized"))
from attention import MultiHeadAttention  # noqa: E402
from bpe import BPETokenizer  # noqa: E402
from configs import (BASIC_CONFIG, BASIC_DATA, BASIC_TRAIN, LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN,  # noqa: E402
                     SMOKE_CONFIG, SMOKE_DATA, SMOKE_TRAIN)
from dataset import GPTDatasetV1  # noqa: E402

SCALES = {"smoke": (SMOKE_CONFIG, SMOKE_DATA, SMOKE_TRAIN), "light": (LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN),
          "basic": (BASIC_CONFIG, BASIC_DATA, BASIC_TRAIN)}
CTX = LIGHT_CONFIG["context_length"]      # configs.py 값 (eungi 브랜치: 128)
VOCAB = LIGHT_CONFIG["vocab_size"]        # 1000
LAYERS = LIGHT_CONFIG["n_layers"]         # 2
DROP = LIGHT_CONFIG["drop_rate"]          # 0.1
OUT = Path(__file__).resolve().parent / "e4_2_report"
RESULTS = OUT / "e4_2_results.json"     # --arch block이면 e4_2_results_block.json
SKIP_ROWS = 8          # 앞쪽 행은 볼 토큰이 몇 개 없어 분포 지표에서 뺀다
SENTENCE = "잔잔한 애니"   # 문장 그림에 쓸 검증 리뷰의 앞부분


# ---------------------------------------------------------------- 모델
class GQAAttention(MultiHeadAttention):
    """3부 전용: 쿼리 헤드는 num_heads개, K·V 헤드는 kv_heads개. K·V 헤드 하나를 쿼리 헤드 여러 개가 같이 쓴다."""

    def __init__(self, d, context_length, dropout, num_heads, kv_heads):
        super().__init__(d, d, context_length, dropout, num_heads)
        assert num_heads % kv_heads == 0
        self.kv_heads = kv_heads
        self.W_key = nn.Linear(d, kv_heads * self.head_dim, bias=False)
        self.W_value = nn.Linear(d, kv_heads * self.head_dim, bias=False)

    def forward(self, x, causal_mask=True, return_attention_weights=False):
        from attention_practice import scaled_dot_product_attention
        B, T, _ = x.shape
        H, D, G = self.num_heads, self.head_dim, self.kv_heads
        q = self.W_query(x).view(B, T, H, D).transpose(1, 2)
        k = self.W_key(x).view(B, T, G, D).transpose(1, 2).repeat_interleave(H // G, dim=1)
        v = self.W_value(x).view(B, T, G, D).transpose(1, 2).repeat_interleave(H // G, dim=1)
        ctx, w = scaled_dot_product_attention(q, k, v, mask=self.mask[:T, :T].bool(), dropout=self.dropout)
        out = self.out_proj(ctx.transpose(1, 2).contiguous().view(B, T, self.d_out))
        return (out, w) if return_attention_weights else out


def attention_with_head_off(mha, x, off):
    """분석 전용(eval): 헤드 off의 문맥 벡터를 0으로 만든 뒤 out_proj. MHA와 같은 계산을 직접 한다."""
    from attention_practice import scaled_dot_product_attention
    B, T, _ = x.shape
    H, D = mha.num_heads, mha.head_dim
    G = getattr(mha, "kv_heads", H)
    q = mha.W_query(x).view(B, T, H, D).transpose(1, 2)
    k = mha.W_key(x).view(B, T, G, D).transpose(1, 2).repeat_interleave(H // G, dim=1)
    v = mha.W_value(x).view(B, T, G, D).transpose(1, 2).repeat_interleave(H // G, dim=1)
    ctx, _ = scaled_dot_product_attention(q, k, v, mask=mha.mask[:T, :T].bool())
    ctx[:, off] = 0.0
    return mha.out_proj(ctx.transpose(1, 2).contiguous().view(B, T, mha.d_out))


class Block(nn.Module):
    def __init__(self, d, heads, kv_heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        if heads == 0:          # 비교 기준: 어텐션 없이(토큰 자기 자신만 보고) 예측
            self.attn = None
        elif kv_heads == heads:
            self.attn = MultiHeadAttention(d, d, CTX, DROP, num_heads=heads)
        else:
            self.attn = GQAAttention(d, CTX, DROP, heads, kv_heads)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(DROP)
        self.weights = None        # 분석용: 마지막 forward의 어텐션 가중치 (B, H, T, T)
        self.head_off = None       # 분석용: 끌 헤드 번호

    def forward(self, x):
        h = self.n1(x)
        if self.attn is None:
            a = torch.zeros_like(h)
        elif self.head_off is None:
            a, self.weights = self.attn(h, return_attention_weights=True)
        else:
            a = attention_with_head_off(self.attn, h, self.head_off)
        x = x + self.drop(a)
        return x + self.drop(self.ff(self.n2(x)))


class MHAOnly(nn.Module):
    """기본 모델: 토큰 임베딩 + 위치 임베딩 -> 직접 짠 MultiHeadAttention 1개 -> 출력층.
    블록(LayerNorm·피드포워드·잔차)과 층 쌓기는 Day 6 범위라 넣지 않는다.
    heads = 0이면 어텐션 없이 임베딩에서 바로 출력 (자기 토큰만 보고 예측하는 비교 기준)."""

    def __init__(self, d, heads, kv_heads=None):
        super().__init__()
        kv_heads = heads if kv_heads is None else kv_heads
        self.tok, self.pos = nn.Embedding(VOCAB, d), nn.Embedding(CTX, d)
        self.drop = nn.Dropout(DROP)
        self.blocks = nn.ModuleList([OnlyAttn(d, heads, kv_heads)])   # 분석 함수와 같은 이름으로 접근
        self.head = nn.Linear(d, VOCAB, bias=False)

    def forward(self, idx):
        x = self.drop(self.tok(idx) + self.pos(torch.arange(idx.shape[1])))
        return self.head(self.blocks[0](x))


class OnlyAttn(nn.Module):
    """MHA 하나를 감싸 분석용 가중치 저장·헤드 끄기만 더한 것 (잔차 없음)."""

    def __init__(self, d, heads, kv_heads):
        super().__init__()
        if heads == 0:
            self.attn = None
        elif kv_heads == heads:
            self.attn = MultiHeadAttention(d, d, CTX, DROP, num_heads=heads)
        else:
            self.attn = GQAAttention(d, CTX, DROP, heads, kv_heads)
        self.weights, self.head_off = None, None

    def forward(self, x):
        if self.attn is None:
            return x
        if self.head_off is None:
            out, self.weights = self.attn(x, return_attention_weights=True)
            return out
        return attention_with_head_off(self.attn, x, self.head_off)


class MiniGPT(nn.Module):
    def __init__(self, d, heads, kv_heads=None):
        super().__init__()
        kv_heads = heads if kv_heads is None else kv_heads
        self.tok, self.pos = nn.Embedding(VOCAB, d), nn.Embedding(CTX, d)
        self.drop = nn.Dropout(DROP)
        self.blocks = nn.ModuleList(Block(d, heads, kv_heads) for _ in range(LAYERS))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)

    def forward(self, idx):
        x = self.drop(self.tok(idx) + self.pos(torch.arange(idx.shape[1])))
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


def loss_of(model, x, y):
    return nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten())


# ---------------------------------------------------------------- 분석 지표
@torch.no_grad()
def head_stats(model, x):
    """층마다 헤드별 엔트로피(퍼짐), 평균 거리(몇 칸 앞을 보나), 헤드끼리 평균 유사도."""
    model.eval()
    model(x)
    T = x.shape[1]
    dist = (torch.arange(T)[:, None] - torch.arange(T)[None, :]).clamp(min=0).float()
    out = []
    for b in model.blocks:
        if b.attn is None:
            continue
        w = b.weights[:, :, SKIP_ROWS:, :]                       # (B, H, T', T)
        ent = -(w * (w + 1e-12).log()).sum(-1).mean((0, 2))      # (H,)
        md = (w * dist[SKIP_ROWS:]).sum(-1).mean((0, 2))         # (H,)
        H = w.shape[1]
        if H > 1:
            u = nn.functional.normalize(w, dim=-1)               # 행마다 코사인 유사도
            sim = torch.einsum("bhtk,bgtk->hg", u, u) / (w.shape[0] * w.shape[2])
            pair = sim[~torch.eye(H, dtype=torch.bool)].mean().item()
        else:
            pair = float("nan")
        W = b.weights                                           # (B, H, T, T)
        prof = []
        for k in range(32):                                     # k칸 앞(대각선에서 k만큼 아래)의 평균 가중치
            rows = torch.arange(max(k, SKIP_ROWS), T)
            prof.append(W[:, :, rows, rows - k].mean((0, 2)))
        prof = torch.stack(prof, -1)                            # (H, 32)
        out.append({"offset_profile": [[round(v, 4) for v in row] for row in prof.tolist()],
                    "entropy": [round(v, 4) for v in ent.tolist()],
                    "mean_dist": [round(v, 3) for v in md.tolist()],
                    "pair_sim": round(pair, 4)})
    return out


@torch.no_grad()
def val_loss(model, batches):
    model.eval()
    return sum(loss_of(model, a, b).item() for a, b in batches) / len(batches)


@torch.no_grad()
def head_ablation(model, batches, base):
    """헤드 하나씩 끄고 Val loss가 얼마나 오르나 (층마다)."""
    res = []
    for b in model.blocks:
        if b.attn is None:
            continue
        row = []
        for h in range(b.attn.num_heads):
            b.head_off = h
            row.append(round(val_loss(model, batches) - base, 4))
        b.head_off = None
        res.append(row)
    return res


@torch.no_grad()
def sentence_weights(model, ids):
    """보고서 그림용: 문장 하나의 층·헤드별 가중치표."""
    model.eval()
    model(ids)
    return [b.weights[0].tolist() for b in model.blocks if b.attn is not None]


# ---------------------------------------------------------------- 학습
def run(d, heads, kv_heads, seed, data, steps, eval_every, use_wandb=False, arch="mha"):
    train_dl, val_batches, probe, sent = data
    torch.manual_seed(seed)
    m = MHAOnly(d, heads, kv_heads) if arch == "mha" else MiniGPT(d, heads, kv_heads)
    n_params = sum(p.numel() for p in m.parameters())
    wb = None
    if use_wandb:   # 선택: pip install wandb && wandb login 후 --wandb
        import wandb
        wb = wandb.init(project="e4_2_heads", name=f"d{d}_h{heads}_kv{kv_heads}_s{seed}", reinit=True,
                        config={"d": d, "heads": heads, "kv_heads": kv_heads, "head_dim": d // heads if heads else 0,
                                "seed": seed, "params": n_params})
    opt = torch.optim.AdamW(m.parameters(), lr=LIGHT_TRAIN["learning_rate"], weight_decay=LIGHT_TRAIN["weight_decay"])
    log, step, train_sum, train_n, t_train = [], 0, 0.0, 0, 0.0
    while step < steps:
        for x, y in train_dl:
            m.train()
            t0 = time.perf_counter()
            loss = loss_of(m, x, y)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), LIGHT_TRAIN["grad_clip"])
            opt.step()
            t_train += time.perf_counter() - t0
            step += 1; train_sum += loss.item(); train_n += 1
            if step % eval_every == 0 or step == 1 or step == steps:
                sw = sentence_weights(m, sent)
                log.append({"step": step, "train": round(train_sum / train_n, 4),
                            "val": round(val_loss(m, val_batches), 4), "heads": head_stats(m, probe),
                            "sent_last": [[[round(v, 4) for v in head[-1]] for head in L] for L in sw]})
                train_sum, train_n = 0.0, 0
                if wb:
                    e = log[-1]
                    wb.log({"train": e["train"], "val": e["val"],
                            **{f"pair_sim_L{i}": hs["pair_sim"] for i, hs in enumerate(e["heads"])}}, step=step)
            if step >= steps:
                break
    if wb:
        wb.finish()
    base = log[-1]["val"]
    return {"d": d, "heads": heads, "kv_heads": kv_heads, "head_dim": d // heads if heads else 0, "seed": seed,
            "params": n_params, "sec_per_step": round(t_train / steps, 5),
            "kv_cache_per_token": LAYERS * kv_heads * (d // heads) * 2 if heads else 0,
            "log": log, "ablation": head_ablation(m, val_batches, base),
            "sentence": sentence_weights(m, sent)}


def set_scale(name):
    """과제 규모(Smoke·Light·Basic) 설정으로 전역값을 바꾼다. 배치·학습률·드롭아웃·문맥 길이·vocab 모두 과제 값."""
    global CTX, VOCAB, DROP, LIGHT_TRAIN, LIGHT_DATA
    cfg, data, train = SCALES[name]
    CTX, VOCAB, DROP = cfg["context_length"], cfg["vocab_size"], cfg["drop_rate"]
    LIGHT_TRAIN, LIGHT_DATA = train, data
    return cfg


def load_data(n_val_batches, train_chars=None):
    train_chars = train_chars or LIGHT_DATA["chars"]
    try:   # 인코딩만 빠른 버전으로 (결과는 과제 버전과 같음, optimized/test_bpe_fast.py로 확인)
        from bpe_fast import FastBPETokenizer as Tok
    except ImportError:
        Tok = BPETokenizer
    tok = Tok().load(ROOT / LIGHT_DATA["vocab_path"])
    train_txt = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")[:train_chars]
    val_txt = (ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")[: max(LIGHT_DATA["chars"] // 5, 20_000)]   # 검증은 최소 2만 자
    train_ds = GPTDatasetV1(train_txt, tok, CTX, CTX)
    val_ds = GPTDatasetV1(val_txt, tok, CTX, CTX)
    g = torch.Generator().manual_seed(0)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=LIGHT_TRAIN["batch_size"], shuffle=True,
                                           drop_last=True, generator=g)
    val_batches = list(torch.utils.data.DataLoader(val_ds, batch_size=LIGHT_TRAIN["batch_size"], drop_last=True))
    val_batches = val_batches[:n_val_batches]
    probe = torch.cat([a for a, _ in val_batches[:4]])                 # 분포 지표용 고정 입력
    # 문장 그림용: 검증 텍스트의 리뷰 한 줄. "좋지만 … 지루"처럼 앞뒤가 뒤집히는 문장을 고정으로 쓰고,
    # 없으면 토큰이 글자 단위로 깨지지 않는(�가 없는) 12~20토큰 리뷰를 고른다.
    sent_ids = None
    lines = [s.strip() for s in val_txt.splitlines()]
    for line in [s for s in lines if s.startswith(SENTENCE)] + lines:
        ids = tok.encode(line)
        if 12 <= len(ids) <= 20 and not any("�" in tok.decode([i]) for i in ids):
            sent_ids = ids
            break
    if sent_ids is None:          # vocab이 작아(Smoke 300) 한글이 바이트 조각으로 깨지면 그대로 쓴다
        line = next((x for x in lines if x.startswith(SENTENCE)), lines[0])
        sent_ids = tok.encode(line)[: min(20, CTX)]
    sent = torch.tensor([sent_ids])
    tokens = [tok.decode([i]) for i in sent_ids]
    print(f"train 시퀀스 {len(train_ds)}개 (배치 {len(train_dl)}개/epoch), val 배치 {len(val_batches)}개")
    return (train_dl, val_batches, probe, sent), tokens


PARTS = {
    "0": [(128, 0, 0)],                                   # 기준: 어텐션 없음
    "1": [(d, 4, 4) for d in (32, 64, 128, 192, 256)],
    "1b": [(d, 4, 4) for d in (384, 512, 768)],         # GPT 쪽 크기까지 더 키우면?
    "2": [(128, h, h) for h in (1, 2, 4, 8, 16)],
    "2b": [(128, h, h) for h in (32, 64)],
    "2c": [(128, 128, 128)],
    # 크기 × 헤드 격자: 헤드 수마다 emb를 키우면 Val loss가 언제부터 오르나
    "g": [(d, h, h) for h in (1, 2, 4, 8, 16) for d in (64, 128, 256, 384, 512, 768)],                             # head_dim 1: emb 128에서 나눌 수 있는 최대               # head_dim 4, 2: 너무 잘게 쪼개면 나빠지나
    "3": [(128, 4, kv) for kv in (4, 2, 1)],
    # 규모 비교: 각 규모의 과제 emb_dim에서 어텐션 없음 + 헤드 수 (과제 헤드 수 포함: Smoke 4, Light 4, Basic 6)
    "s": None,
    "r": "Day 6 residual rerun: mha_res and userblock, Smoke/Light, heads 0/1/4/16",
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="2", choices=["0", "1", "1b", "2", "2b", "2c", "3", "g", "s", "r", "all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--val-batches", type=int, default=25)
    ap.add_argument("--scale", default="light", choices=["smoke", "light", "basic"],
                    help="과제 규모 설정 전체(vocab·문맥 길이·emb·드롭아웃·배치·학습률·데이터 양)를 따른다")
    ap.add_argument("--data", default="light", choices=["light", "basic"],
                    help="학습 텍스트 양: light 10만 자(기준) / basic 150만 자. vocab은 Light 1,000 그대로, 검증 데이터도 같음")
    ap.add_argument("--arch", default="mha", choices=["mha", "block"],
                    help="mha: 임베딩 -> 직접 짠 MHA 1개 -> 출력 (기본) / block: 블록 2층 (참고용)")
    ap.add_argument("--wandb", action="store_true", help="W&B에도 기록 (선택)")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    if args.part == "r":
        from e6_report.e6_residual_runner import run_suite
        run_suite(args.seeds, args.steps, args.eval_every, args.val_batches)
        raise SystemExit(0)

    cfg = set_scale(args.scale)
    PARTS["s"] = [(cfg["emb_dim"], h, h) for h in
                  {"smoke": (0, 1, 2, 4, 8, 16), "light": (0, 1, 2, 4, 8, 16),
                   "basic": (0, 1, 2, 4, 6, 8, 16)}[args.scale]]
    chars = None if args.data == "light" else BASIC_DATA["chars"]
    data, tokens = load_data(args.val_batches, chars)
    OUT.mkdir(exist_ok=True)
    if args.arch == "block":
        RESULTS = OUT / "e4_2_results_block.json"
    store = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"runs": {}}
    store["sentence_tokens"] = tokens
    store["settings"] = {"steps": args.steps, "eval_every": args.eval_every, "ctx": CTX, "layers": LAYERS,
                         "drop": DROP, **LIGHT_TRAIN}
    parts = ["0", "1", "2", "3"] if args.part == "all" else [args.part]
    for part in parts:
        for d, h, kv in PARTS[part]:
            for seed in args.seeds:
                key = (f"d{d}_h{h}_kv{kv}_s{seed}" + ("" if args.data == "light" else f"_{args.data}")
                       + ("" if args.scale == "light" else f"_{args.scale}"))
                if key in store["runs"]:
                    print("건너뜀(이미 있음):", key)
                    continue
                t0 = time.time()
                r = run(d, h, kv, seed, data, args.steps, args.eval_every, args.wandb, args.arch)
                r["data"], r["steps"], r["arch"], r["scale"] = args.data, args.steps, args.arch, args.scale
                store["runs"][key] = r
                RESULTS.write_text(json.dumps(store))
                print(f"[{part}부] {key}: 파라미터 {r['params']:,} | val {r['log'][0]['val']:.3f} -> "
                      f"{r['log'][-1]['val']:.3f} (train {r['log'][-1]['train']:.3f}) | "
                      f"{r['sec_per_step']*1000:.1f} ms/step | {time.time()-t0:.0f}s")
