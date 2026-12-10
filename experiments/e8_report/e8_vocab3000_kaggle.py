# -*- coding: utf-8 -*-
"""
어휘를 1,000 → 3,000으로 키우면 어텐션의 몫이 커질까? (Kaggle GPU 1장, 약 15~20분)

하는 일 (저장소 루트에서 실행):
  1) 같은 사전 학습 글로 BPE 어휘 3,000을 학습한다 (FastBPETokenizer).
  2) 최종 모델과 같은 설정(임베딩 384, 헤드 4, 블록 8, 배치 8, lr 3e-4, 조기 종료)으로 사전 학습 파일 전체를 학습한다.
  3) 다 학습한 모델에서 시험할 때만 어텐션 / FFN / 둘 다를 꺼서 val 손실을 잰다.
     맞힐 토큰을 "단어를 이어 가는 조각"과 "새 단어의 첫 조각"으로 나눠서도 잰다.
  4) 블록별로 바로 앞 토큰에 준 가중치를 잰다.
어휘가 다르면 손실 값 자체는 비교할 수 없으므로, "둘 다 껐을 때 늘어난 손실 중 어텐션만 끈 몫"으로 어휘 1,000과 비교한다.
  (어휘 1,000 결과: 전체 52%, 이어 가는 조각 49%, 새 단어 첫 조각 71%, 이어 가는 조각 비율 74%)

실행:
    python e8_vocab3000_kaggle.py
결과:
    e8_vocab3000.json, data/e8_backbone_vocab3000.pth
"""
import json, math, random, sys, time, argparse
from pathlib import Path
import torch, torch.nn.functional as F

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from configs import LIGHT_CONFIG, LIGHT_TRAIN          # noqa: E402
from model import GPTModel                              # noqa: E402
from bpe_fast import FastBPETokenizer                   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vocab", type=int, default=3000)
ap.add_argument("--bpe-chars", type=int, default=0, help="BPE 학습에 쓸 글자 수, 0이면 사전 학습 글 전체")
ap.add_argument("--lm-chars", type=int, default=0, help="사전 학습 글자 수, 0이면 파일 전체")
ap.add_argument("--eval-every", type=int, default=100)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--max-steps", type=int, default=30000)
ap.add_argument("--batch-size", type=int, default=8)
a = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
random.seed(0); torch.manual_seed(0)
t0 = time.time()
train_txt = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")
val_txt = (ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")
if a.lm_chars: train_txt, val_txt = train_txt[:a.lm_chars], val_txt[:a.lm_chars // 5]

# 1) BPE
vocab_path = ROOT / f"data/nsmc_bpe_vocab_{a.vocab}.json"
tok = FastBPETokenizer(vocab_size=a.vocab)
if vocab_path.exists():
    tok.load(str(vocab_path))
else:
    tok.train(train_txt[:a.bpe_chars] if a.bpe_chars else train_txt); tok.save(str(vocab_path))
V = len(tok.id_to_token)
print(f"[BPE] 어휘 {V}개 ({time.time()-t0:.0f}s)", flush=True)

def encode_chunks(txt, T):
    ids = tok.encode(txt); n = (len(ids) - 1) // T
    x = torch.tensor(ids[:n * T]).view(n, T); y = torch.tensor(ids[1:n * T + 1]).view(n, T)
    return x, y
T = LIGHT_CONFIG["context_length"]
tx, ty = encode_chunks(train_txt, T); vx, vy = encode_chunks(val_txt, T)
print(f"[encode] train {len(train_txt):,}자 → {len(tx):,}개 시퀀스, val {len(vx):,}개 ({time.time()-t0:.0f}s)", flush=True)

# 2) 사전 학습 (최종 모델과 같은 설정, 어휘만 다름)
cfg = {**LIGHT_CONFIG, "vocab_size": V, "emb_dim": 384, "n_layers": 8, "n_heads": 4}
model = GPTModel(cfg).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=LIGHT_TRAIN["learning_rate"], weight_decay=LIGHT_TRAIN["weight_decay"])
out = ROOT / f"data/e8_backbone_vocab{V}.pth"

@torch.no_grad()
def val_loss(m, bs=32):
    m.eval(); tot = cnt = 0
    for i in range(0, len(vx), bs):
        x, y = vx[i:i+bs].to(dev), vy[i:i+bs].to(dev)
        tot += F.cross_entropy(m(x).flatten(0, 1), y.flatten(), reduction="sum").item(); cnt += y.numel()
    m.train(); return tot / cnt

best, best_step, bad, step, hist = math.inf, 0, 0, 0, []
g = torch.Generator().manual_seed(0); stop = False
while not stop:
    for idx in torch.randperm(len(tx), generator=g).split(a.batch_size):
        if len(idx) < a.batch_size: continue
        x, y = tx[idx].to(dev), ty[idx].to(dev)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), LIGHT_TRAIN["grad_clip"]); opt.step(); step += 1
        if step % a.eval_every == 0:
            v = val_loss(model); hist.append((step, round(v, 4)))
            if v < best - 1e-4:
                best, best_step, bad = v, step, 0; torch.save({"model_state_dict": model.state_dict(), "config": cfg}, out)
            else:
                bad += 1
            print(f"  step {step}: train {loss.item():.4f} val {v:.4f} (best {best:.4f} @ {best_step})", flush=True)
            if bad >= a.patience or step >= a.max_steps: stop = True; break
print(f"[사전 학습] best val {best:.4f} @ {best_step} ({time.time()-t0:.0f}s)", flush=True)
model.load_state_dict(torch.load(out, map_location=dev, weights_only=True)["model_state_dict"]); model.eval()

# 3) 끄기 실험 (시험할 때만): 어텐션은 자기 자신만 보게, FFN은 출력 0
def switch(m, att_off, ffn_off):
    for b in m.trf_blocks:
        k = b.att.mask.shape[0]
        b.att.mask.copy_((1 - torch.eye(k, device=b.att.mask.device)) if att_off else torch.triu(torch.ones(k, k, device=b.att.mask.device), 1))
        if hasattr(b.ff, "_h"): b.ff._h.remove(); del b.ff._h
        if ffn_off: b.ff._h = b.ff.register_forward_hook(lambda mod, i, o: torch.zeros_like(o))

dec = {i: tok.decode([i]) for i in range(V)}
start = torch.tensor([[dec[t][:1] in (" ", "\n") for t in r] for r in vy.tolist()])   # 새 단어의 첫 조각
res = {"vocab": V, "best_val": best, "best_step": best_step, "params": sum(p.numel() for p in model.parameters()),
       "word_internal_ratio": (~start).float().mean().item(), "hist": hist, "ablation": {}}
for name, at, ff in [("전체", 0, 0), ("어텐션 끔", 1, 0), ("FFN 끔", 0, 1), ("둘 다 끔", 1, 1)]:
    switch(model, at, ff)
    with torch.no_grad():
        ce = torch.cat([F.cross_entropy(model(vx[i:i+32].to(dev)).flatten(0, 1), vy[i:i+32].to(dev).flatten(), reduction="none").cpu()
                        for i in range(0, len(vx), 32)]).view(len(vx), T)
    res["ablation"][name] = {"전체": ce.mean().item(), "이어 가는 조각": ce[~start].mean().item(), "새 단어 첫 조각": ce[start].mean().item()}
switch(model, 0, 0)
A = res["ablation"]
res["attention_share"] = {k: (A["어텐션 끔"][k] - A["전체"][k]) / (A["둘 다 끔"][k] - A["전체"][k]) for k in ["전체", "이어 가는 조각", "새 단어 첫 조각"]}

# 4) 블록별 바로 앞 토큰 가중치
W = []
hs = [b.norm1.register_forward_hook(lambda mod, i, o, b=b: W.append(b.att(o, return_attention_weights=True)[1].mean((0, 1)).cpu())) for b in model.trf_blocks]
with torch.no_grad(): model(vx[:40].to(dev))
for h in hs: h.remove()
res["prev_token_weight_by_block"] = [w.diagonal(-1).mean().item() for w in W]

json.dump(res, open("e8_vocab3000.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "hist"}, ensure_ascii=False, indent=1))
print("저장: e8_vocab3000.json")
