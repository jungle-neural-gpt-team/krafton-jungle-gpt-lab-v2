# -*- coding: utf-8 -*-
"""
E4-1 추가: 학습률이 높으면 학습 중 attention 점수가 더 빨리/크게 커지나? (÷√D 있음, 헤드 4)
같은 단순 언어 모델(e4_1_tiny_lm.py)에서 학습률만 바꾼다: 3e-4(기준) / 1e-3 / 3e-3 / 1e-2
추가 기록: q, k 칸의 표준편차 σ_q, σ_k  →  수식 '÷√D 후 점수 크기 ≈ σ_q·σ_k (+ 정렬)' 확인
"""
import json, math, sys
from pathlib import Path
import torch, torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e4_1_tiny_lm as base  # noqa: E402
if len(sys.argv) > 2: base.EPOCHS = int(sys.argv[2])
from e4_1_tiny_lm import TinyLM, loss_of, ROOT, T, C  # noqa: E402
from bpe import BPETokenizer  # noqa: E402
from configs import LIGHT_DATA, LIGHT_TRAIN  # noqa: E402
from dataset import GPTDatasetV1  # noqa: E402

LRS = [float(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [3e-4, 1e-3, 3e-3, 1e-2]
H = 4


def qk_stats(m, x):
    with torch.no_grad():
        e = m.tok(x) + m.pos(torch.arange(x.shape[1]))
        q, k, _ = m.attn.qkv(e).split(C, dim=-1)
        sq, sk = q.std().item(), k.std().item()
        D = C // H
        qh = q.view(*q.shape[:2], H, D).transpose(1, 2)
        kh = k.view(*k.shape[:2], H, D).transpose(1, 2)
        cos = nn.functional.cosine_similarity(qh.unsqueeze(-2), kh.unsqueeze(-3), dim=-1)
        vis = ~m.attn.mask[: x.shape[1], : x.shape[1]]
        return sq, sk, cos[..., vis].std().item()


def row_peaks(m, x):
    """줄(토큰)마다 1등 비율. 앞쪽 64개 토큰은 볼 토큰이 적어 저절로 높으므로 뒤쪽 절반만 (몰빵 지표와 같은 범위)"""
    with torch.no_grad():
        e = m.tok(x) + m.pos(torch.arange(x.shape[1]))
        q, k, _ = m.attn.qkv(e).split(C, dim=-1)
        D = C // H; t = x.shape[1]
        qh = q.view(*q.shape[:2], H, D).transpose(1, 2)
        kh = k.view(*k.shape[:2], H, D).transpose(1, 2)
        s = (qh @ kh.transpose(-2, -1)) / math.sqrt(D)
        w = torch.softmax(s.masked_fill(m.attn.mask[:t, :t], float("-inf")), dim=-1)
        return w[..., t // 2:, :].max(-1).values.flatten()


def run(lr, train_dl, val_batches):
    torch.manual_seed(0)
    m = TinyLM(H, True)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=LIGHT_TRAIN["weight_decay"])
    log, n, recent = [], 0, []
    for _ in range(base.EPOCHS):
        for x, y in train_dl:
            m.train()
            loss = loss_of(m, x, y)
            opt.zero_grad(); loss.backward(); opt.step(); n += 1
            recent = (recent + [loss.item()])[-base.EVAL_EVERY:]
            if n % base.EVAL_EVERY == 0 or n == 1:
                m.eval()
                with torch.no_grad():
                    vl = sum(loss_of(m, a, b).item() for a, b in val_batches) / len(val_batches)
                    _ = m(val_batches[0][0])
                    std_h, peak = m.attn.last
                sq, sk, cs = qk_stats(m, val_batches[0][0])
                rows = row_peaks(m, val_batches[0][0])
                log.append({"batches": n, "train": sum(recent) / len(recent), "val": vl,
                            "rows_over_0.9": (rows > 0.9).float().mean().item(),
                            "rows_over_0.98": (rows > 0.98).float().mean().item(), "score_std": std_h.mean().item(), "peak": peak.item(),
                            "sigma_q": sq, "sigma_k": sk, "cos_std": cs})
    return log


if __name__ == "__main__":
    tok = BPETokenizer().load(ROOT / LIGHT_DATA["vocab_path"])
    tr = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")[: LIGHT_DATA["chars"]]
    va = (ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")[: LIGHT_DATA["chars"] // 10]
    torch.manual_seed(0)
    train_dl = torch.utils.data.DataLoader(GPTDatasetV1(tr, tok, T, T), batch_size=LIGHT_TRAIN["batch_size"], shuffle=True, drop_last=True)
    val_batches = list(torch.utils.data.DataLoader(GPTDatasetV1(va, tok, T, T), batch_size=LIGHT_TRAIN["batch_size"], drop_last=True))
    res = {}
    for lr in LRS:
        res[str(lr)] = log = run(lr, train_dl, val_batches)
        a, b = log[0], log[-1]
        best = min(r["val"] for r in log)
        print(f"lr {lr:g}: val {b['val']:.2f} (best {best:.2f}) | std {a['score_std']:.2f}->{b['score_std']:.2f} | "
              f"peak {a['peak']:.2f}->{b['peak']:.2f} | sq*sk {a['sigma_q']*a['sigma_k']:.2f}->{b['sigma_q']*b['sigma_k']:.2f}", flush=True)
    out = Path(__file__).resolve().parent / "e4_report"
    out.mkdir(exist_ok=True)
    name = "e4_1_lr_sweep_results.json" if len(sys.argv) < 2 else f"e4_1_lr_sweep_{sys.argv[1]}.json"
    json.dump(res, open(out / name, "w"))
