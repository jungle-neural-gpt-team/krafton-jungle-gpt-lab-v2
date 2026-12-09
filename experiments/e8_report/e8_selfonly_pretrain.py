# -*- coding: utf-8 -*-
"""
대조군 백본: 같은 384 · 8 구조를, 어텐션이 "자기 자신(방금 토큰)만" 보게 막고 사전 학습한다.
e8_tune_finetune.py pretrain과 같은 데이터(Light 10만 자) · 설정(배치 8, lr 3e-4, wd 0.1, 클리핑 1.0,
25 step마다 평가, 6번 연속 나빠지면 멈춤, 최저 지점 저장)을 쓴다. 다른 것은 mask 하나뿐이다.

사용 (저장소 루트에서):
    python experiments/e8_report/e8_selfonly_pretrain.py
"""
import sys, time, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from configs import LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN
from model import GPTModel
from bpe import BPETokenizer
from dataset import create_dataloader_v1
from train import calc_loss_batch

def main(max_steps=1500, eval_every=25, patience=6, device="cuda" if torch.cuda.is_available() else "cpu"):
    torch.manual_seed(0)
    cfg = {**LIGHT_CONFIG, "emb_dim": 384, "n_layers": 8, "n_heads": 4}
    tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(str(ROOT / LIGHT_DATA["vocab_path"]))
    tr_txt = open(ROOT / "data/nsmc_lm_train.txt", encoding="utf-8").read()[:LIGHT_DATA["chars"]]
    va_txt = open(ROOT / "data/nsmc_lm_val.txt", encoding="utf-8").read()[:LIGHT_DATA["chars"] // 5]
    ctx = cfg["context_length"]
    tr = create_dataloader_v1(tr_txt, tok, batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx, stride=ctx, shuffle=True, drop_last=True)
    va = create_dataloader_v1(va_txt, tok, batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx, stride=ctx, shuffle=False, drop_last=False)
    model = GPTModel(cfg).to(device)
    for b in model.trf_blocks:                       # 핵심: 자기 자신만 보게 (대각선 말고 전부 가림)
        b.att.mask.copy_(1 - torch.eye(b.att.mask.shape[0], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=LIGHT_TRAIN["learning_rate"], weight_decay=LIGHT_TRAIN["weight_decay"])
    def val_loss():
        model.eval(); s = c = 0
        with torch.no_grad():
            for xb, yb in va:
                s += calc_loss_batch(xb, yb, model, device).item(); c += 1
        model.train(); return s / c
    best, best_step, bad, step, t0 = 1e9, 0, 0, 0, time.time()
    out = ROOT / "data/e8_backbone_e7best_selfonly.pth"
    while step < max_steps:
        for xb, yb in tr:
            loss = calc_loss_batch(xb, yb, model, device)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), LIGHT_TRAIN["grad_clip"]); opt.step(); step += 1
            if step % eval_every == 0:
                v = val_loss()
                if v < best:
                    best, best_step, bad = v, step, 0
                    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "self_only": True}, out)
                else:
                    bad += 1
                print(f"step {step}: train {loss.item():.4f} val {v:.4f} (best {best:.4f} @ {best_step}) {time.time()-t0:.0f}s", flush=True)
                if bad >= patience or step >= max_steps:
                    print(f"== self-only: best val {best:.4f} @ step {best_step} → {out.name}"); return
    print(f"== self-only: best val {best:.4f} @ step {best_step} → {out.name}")

if __name__ == "__main__":
    main()
