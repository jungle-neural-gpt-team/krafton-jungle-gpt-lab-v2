# -*- coding: utf-8 -*-
"""
어텐션이 없으면 리뷰 분류가 되는가?

같은 384 · 8 구조에서 모든 블록의 어텐션이 "자기 자신만" 보게 막는다(대각선만 남긴 mask).
이러면 위치 사이에 정보가 전혀 오가지 않는다. FFN · 숏컷 · LayerNorm은 그대로다.
  1) 그 상태로 사전 학습 (Light 10만 자, e8_selfonly_pretrain.py와 같음)
  2) 그 상태로 미세 튜닝 · test (Light 백본 76.3%와 같은 설정: 전체 학습 · BCE · lr 1e-4 · 배치 64 · 5 epoch,
     분류 train 앞 2만 4천 / val 6천 / test 1만)
마지막 진짜 토큰 위치는 자기 토큰만 보므로, 리뷰 전체가 아니라 마지막 토큰 하나로 판정하게 된다.

사용 (저장소 루트에서):
    python experiments/e8_report/e8_no_attention.py            # 사전 학습(없으면) + 미세 튜닝 시드 0 1
    python experiments/e8_report/e8_no_attention.py --smoke    # 코드 확인용 (아주 작게)
"""
import argparse, json, sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "train_tune_optimized"))
import e8_tune_finetune as m
from finetune import load_sentiment_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SELF = ROOT / "data/e8_backbone_e7best_selfonly.pth"

def self_only(model):
    for b in model.trf_blocks:
        b.att.mask.copy_(1 - torch.eye(b.att.mask.shape[0], device=b.att.mask.device))
    return model

# 1) 사전 학습
if a.smoke:
    SELF = m.ckpt_path("e7best")                     # 코드 확인만: 기존 백본으로 대신
elif not SELF.exists():
    import e8_selfonly_pretrain
    e8_selfonly_pretrain.main()

# 2) 미세 튜닝도 같은 mask로
m.ckpt_path = lambda name: SELF
_build = m.build_classifier
m.build_classifier = lambda *args, **kw: self_only(_build(*args, **kw))

n_tr, n_va, n_te, ep = (200, 100, 200, 1) if a.smoke else (24000, 6000, 10000, 5)
tr_file = ROOT / "data/nsmc_sentiment_train_orig.jsonl"     # Kaggle에서 train 파일을 바꿔 둔 경우 원본을 쓴다
if not tr_file.exists():
    tr_file = ROOT / "data/nsmc_sentiment_train.jsonl"
tok = m.load_tokenizer(); ctx = m.LIGHT_CONFIG["context_length"]; pad = tok.get_pad_id()
tr = m.encode_rows(load_sentiment_jsonl(tr_file, limit=n_tr), tok, ctx)
va = m.encode_rows(load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_val.jsonl", limit=n_va), tok, ctx)
te = m.encode_rows(load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_test.jsonl", limit=n_te), tok, ctx)
print(f"train 파일 {tr_file.name} | train {len(tr)} / val {len(va)} / test {len(te)}", flush=True)
config = {"backbone": "e7best", "unfreeze": "all", "loss": "bce", "lr": 1e-4, "batch_size": 64,
          "weight_decay": 0.1, "epochs": ep}
out = {"what": "어텐션을 자기 자신만 보게 막은 384 · 8 (사전 학습 · 미세 튜닝 모두)", "config": config,
       "train_file": tr_file.name, "n_test": len(te), "seeds": {}}
for s in a.seeds:
    model, hist = m.train_classifier(config, tr, va, pad, dev, seed=s)
    tl, ta = m.cls_eval(model, te, pad, "bce", dev)
    out["seeds"][s] = {"hist": hist, "test_loss": tl, "test_acc": ta}
    print(f"seed {s}: " + " | ".join(f"ep{h['epoch']} train {h['train_acc']:.3f} val {h['val_acc']:.3f}" for h in hist)
          + f" | test {tl:.4f}/{ta:.4f}", flush=True)
accs = [v["test_acc"] for v in out["seeds"].values()]
out["test_acc_mean"] = sum(accs) / len(accs)
name = "e8_no_attention_smoke.json" if a.smoke else "e8_no_attention.json"
json.dump(out, open(HERE / name, "w"), ensure_ascii=False, indent=1)
print(f"어텐션 없음 test acc 평균 {out['test_acc_mean']:.4f} → {name}")
