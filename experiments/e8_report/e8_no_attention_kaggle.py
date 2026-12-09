# 어텐션이 없으면 리뷰 분류가 되는가? (사전 학습 + 미세 튜닝, 파일 하나)
# 같은 384·8에서 모든 블록의 어텐션이 "자기 자신만" 보게 막는다. FFN·숏컷·LN은 그대로.
# 비교 대상: 같은 설정의 어텐션 있는 백본 76.3% (분류 train 1~24,000번)
import json, sys, time, torch
from pathlib import Path
ROOT = Path.cwd(); HERE = ROOT / "experiments/e8_report"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "train_tune_optimized"))
from configs import LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN
from model import GPTModel
from bpe import BPETokenizer
from dataset import create_dataloader_v1
from train import calc_loss_batch
from finetune import load_sentiment_jsonl
import e8_tune_finetune as m
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SELF = ROOT / "data/e8_backbone_e7best_selfonly.pth"
def self_only(model):
    for b in model.trf_blocks:
        b.att.mask.copy_(1 - torch.eye(b.att.mask.shape[0], device=b.att.mask.device))
    return model
# 1) 사전 학습 (Light 10만 자, 배치 8, lr 3e-4, wd 0.1, 클리핑 1.0, 25 step마다 평가, 6번 연속 나빠지면 멈춤)
if not SELF.exists():
    torch.manual_seed(0)
    cfg = {**LIGHT_CONFIG, "emb_dim": 384, "n_layers": 8, "n_heads": 4}
    tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(str(ROOT / LIGHT_DATA["vocab_path"]))
    tr_txt = open(ROOT / "data/nsmc_lm_train.txt", encoding="utf-8").read()[:LIGHT_DATA["chars"]]
    va_txt = open(ROOT / "data/nsmc_lm_val.txt", encoding="utf-8").read()[:LIGHT_DATA["chars"] // 5]
    ctx = cfg["context_length"]
    tr = create_dataloader_v1(tr_txt, tok, batch_size=8, max_length=ctx, stride=ctx, shuffle=True, drop_last=True)
    va = create_dataloader_v1(va_txt, tok, batch_size=8, max_length=ctx, stride=ctx, shuffle=False, drop_last=False)
    model = self_only(GPTModel(cfg).to(dev))
    opt = torch.optim.AdamW(model.parameters(), lr=LIGHT_TRAIN["learning_rate"], weight_decay=LIGHT_TRAIN["weight_decay"])
    def vloss():
        model.eval(); t = n = 0
        with torch.no_grad():
            for xb, yb in va: t += calc_loss_batch(xb, yb, model, dev).item(); n += 1
        model.train(); return t / n
    best, bstep, bad, step, done = 1e9, 0, 0, 0, False
    while not done:
        for xb, yb in tr:
            loss = calc_loss_batch(xb, yb, model, dev); opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
            if step % 25 == 0:
                v = vloss()
                if v < best:
                    best, bstep, bad = v, step, 0
                    torch.save({"model_state_dict": model.state_dict(), "config": cfg}, SELF)
                else: bad += 1
                print(f"[사전 학습 · 어텐션 없음] step {step}: val {v:.4f} (best {best:.4f} @ {bstep})", flush=True)
                if bad >= 6 or step >= 1500: done = True; break
    print(f"== 어텐션 없음 사전 학습: best val {best:.4f} @ {bstep} (어텐션 있음은 4.7405 @ 400)", flush=True)
# 2) 미세 튜닝도 같은 mask
m.ckpt_path = lambda name: SELF
_build = m.build_classifier
m.build_classifier = lambda *a, **k: self_only(_build(*a, **k))
trf = ROOT / "data/nsmc_sentiment_train_orig.jsonl"
if not trf.exists(): trf = ROOT / "data/nsmc_sentiment_train.jsonl"
tok = m.load_tokenizer(); ctx = LIGHT_CONFIG["context_length"]; pad = tok.get_pad_id()
tr = m.encode_rows(load_sentiment_jsonl(trf, limit=24000), tok, ctx)
va = m.encode_rows(load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_val.jsonl", limit=6000), tok, ctx)
te = m.encode_rows(load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_test.jsonl", limit=10000), tok, ctx)
print(f"분류 train 파일 {trf.name}: train {len(tr)} / val {len(va)} / test {len(te)}", flush=True)
config = {"backbone": "e7best", "unfreeze": "all", "loss": "bce", "lr": 1e-4, "batch_size": 64, "weight_decay": 0.1, "epochs": 5}
out = {"what": "어텐션이 자기 자신만 보는 384·8 (사전 학습·미세 튜닝 모두)", "train_file": trf.name, "seeds": {}}
for s in [0, 1]:
    model, hist = m.train_classifier(config, tr, va, pad, dev, seed=s)
    tl, ta = m.cls_eval(model, te, pad, "bce", dev)
    out["seeds"][s] = {"hist": hist, "test_loss": tl, "test_acc": ta}
    print(f"seed {s}: " + " | ".join(f"ep{h['epoch']} train {h['train_acc']:.3f} val {h['val_acc']:.3f}" for h in hist) + f" | test {ta:.4f}", flush=True)
out["test_acc_mean"] = sum(v["test_acc"] for v in out["seeds"].values()) / 2
json.dump(out, open(HERE / "e8_no_attention.json", "w"), ensure_ascii=False, indent=1)
print(f"== 어텐션 없음 test 평균 {out['test_acc_mean']:.4f} (어텐션 있음 0.763)", flush=True)
