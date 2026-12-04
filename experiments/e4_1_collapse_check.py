# -*- coding: utf-8 -*-
"""
E4-1 결론 ⑤ 확인: ÷√D가 있어도 학습률이 너무 크면 학습 중에 몰빵 구역으로 넘어가나? warmup이 막나?
단순 모델(헤드 4, D 32, ÷√D 있음), 학습률 3e-4(기준) / 3e-2 / 1e-1, 각각 warmup 없음 / 있음(처음 200배치 동안 0 → 목표 학습률로 선형 증가).
10배치마다 검증 배치에서 몰빵 줄(1등 가중치 비율 0.98 이상) 비율, 점수 표준편차, train / val loss를 기록한다.
실행: python experiments/e4_1_collapse_check.py [학습률들] [배치 수]
"""
import json, math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4_1_tiny_lm import TinyLM, loss_of, ROOT, T, C, BPETokenizer, LIGHT_DATA, GPTDatasetV1  # noqa: E402

H, WARM, EVERY = 4, 200, 10
LRS = [float(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else [3e-4, 3e-2, 1e-1]
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 600


def stats(m, x):
    with torch.no_grad():
        e = m.tok(x) + m.pos(torch.arange(T))
        q, k, _ = m.attn.qkv(e).split(C, dim=-1)
        D = C // H
        q = q.view(*q.shape[:2], H, D).transpose(1, 2); k = k.view(*k.shape[:2], H, D).transpose(1, 2)
        s = q @ k.transpose(-2, -1) / math.sqrt(D)
        w = torch.softmax(s.masked_fill(m.attn.mask, float("-inf")), dim=-1)[..., T // 2:, :].max(-1).values
        vis = ~m.attn.mask
        return (w > 0.98).float().mean().item(), w.mean().item(), s[..., vis].std().item()


if __name__ == "__main__":
    tok = BPETokenizer().load(ROOT / LIGHT_DATA["vocab_path"])
    tr = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")[: LIGHT_DATA["chars"]]
    va = (ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")[: LIGHT_DATA["chars"] // 10]
    torch.manual_seed(0)
    dl = torch.utils.data.DataLoader(GPTDatasetV1(tr, tok, T, T), batch_size=8, shuffle=True, drop_last=True)
    vb = list(torch.utils.data.DataLoader(GPTDatasetV1(va, tok, T, T), batch_size=8, drop_last=True))
    res = {}
    for lr in LRS:
        for warm in (False, True):
            key = f"{lr:g}_{'warmup' if warm else 'nowarmup'}"
            torch.manual_seed(0)
            m = TinyLM(H, True)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.1)
            n, log, recent = 0, [], []
            while n < STEPS:
                for x, y in dl:
                    for g in opt.param_groups:
                        g["lr"] = lr * min(1.0, (n + 1) / WARM) if warm else lr
                    l = loss_of(m, x, y); opt.zero_grad(); l.backward(); opt.step(); n += 1
                    recent = (recent + [l.item()])[-EVERY:]
                    if n % EVERY == 0 or n == 1:
                        with torch.no_grad():
                            vl = sum(loss_of(m, a, b).item() for a, b in vb[:4]) / 4
                        o98, pk, sd = stats(m, vb[0][0])
                        log.append({"batches": n, "train": sum(recent) / len(recent), "val": vl,
                                    "over_0.98": o98, "peak": pk, "score_std": sd})
                    if n >= STEPS: break
            res[key] = log
            mx = max(log, key=lambda r: r["over_0.98"])
            print(f"{key}: max over_0.98 {mx['over_0.98']:.2f} @ {mx['batches']} | end over {log[-1]['over_0.98']:.2f} "
                  f"std {log[-1]['score_std']:.1f} train {log[-1]['train']:.2f} val {log[-1]['val']:.2f}", flush=True)
    name = "e4_1_collapse_results.json" if len(sys.argv) < 2 else f"e4_1_collapse_{sys.argv[1]}.json"
    json.dump(res, open(Path(__file__).resolve().parent / "e4_report" / name, "w"))
