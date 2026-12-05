# -*- coding: utf-8 -*-
"""
E4-1 증명용: (1) ÷√D가 없으면 몰빵 줄이 생기나? (2) 몰빵 줄은 정말 고칠 신호(기울기)가 ≈ 0인가?
단순 모델(헤드 1, D 128)을 ÷√D 있음 / 없음으로 300배치 학습하며
 - 정해진 배치마다 검증 배치에서 1등 비율이 0.9, 0.98을 넘는 줄의 비율을 기록
 - ÷√D 없음 모델은 200배치 시점에 줄마다 1등 비율과 점수·쿼리 벡터의 기울기를 재서 구간별 평균
같은 모델 안에서 줄끼리 비교하므로 스케일링 구현 방식(q × √D)의 영향이 없다.
실행: python experiments/e4_1_row_grad_check.py  (CPU 약 2분)
"""
import json, math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4_1_tiny_lm import TinyLM, loss_of, ROOT, T, C, BPETokenizer, LIGHT_DATA, GPTDatasetV1  # noqa: E402

CHECK = (1, 50, 100, 150, 200, 250, 300)
BINS = [(0, .5), (.5, .9), (.9, .98), (.98, .999), (.999, 1.01)]


def probe(m, scale, x, y):
    """같은 계산을 손으로 다시 해서 줄마다 1등 비율, 점수 기울기, 쿼리 기울기를 잡는다 (뒤쪽 절반 토큰)"""
    a = m.attn
    e = m.tok(x) + m.pos(torch.arange(T))
    q, k, v = a.qkv(e).split(C, dim=-1)
    q.retain_grad()
    s = (q if scale else q * math.sqrt(C)) @ k.transpose(-2, -1) / math.sqrt(C)
    s.retain_grad()
    w = torch.softmax(s.masked_fill(a.mask, float("-inf")), dim=-1)
    out = m.head(m.norm(e + a.out(w @ v)))
    torch.nn.functional.cross_entropy(out.flatten(0, 1), y.flatten()).backward()
    r = slice(T // 2, T)
    m.zero_grad()
    return (w[:, r].max(-1).values.detach().flatten(), s.grad[:, r].abs().sum(-1).flatten(),
            q.grad[:, r].norm(dim=-1).flatten(), (w * (1 - w))[:, r].max(-1).values.detach().flatten())


if __name__ == "__main__":
    tok = BPETokenizer().load(ROOT / LIGHT_DATA["vocab_path"])
    tr = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")[: LIGHT_DATA["chars"]]
    va = (ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")[: LIGHT_DATA["chars"] // 10]
    torch.manual_seed(0)
    dl = torch.utils.data.DataLoader(GPTDatasetV1(tr, tok, T, T), batch_size=8, shuffle=True, drop_last=True)
    xv, yv = next(iter(torch.utils.data.DataLoader(GPTDatasetV1(va, tok, T, T), batch_size=8)))
    res = {}
    for scale in (True, False):
        key = "scale" if scale else "noscale"
        torch.manual_seed(0)
        m = TinyLM(1, scale)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.1)
        n, log = 0, []
        while n < max(CHECK):
            for x, y in dl:
                l = loss_of(m, x, y); opt.zero_grad(); l.backward(); opt.step(); n += 1
                if n in CHECK:
                    peak, gs, gq, dv = probe(m, scale, xv, yv)
                    log.append({"batches": n, "over_0.9": (peak > .9).float().mean().item(),
                                "over_0.98": (peak > .98).float().mean().item(), "peak": peak.mean().item()})
                    if n == 200 and not scale:
                        res["bins_noscale_200"] = [
                            {"range": [lo, min(hi, 1)], "rows": int(i.sum()), "deriv": dv[i].mean().item(),
                             "grad_s": gs[i].mean().item(), "grad_q": gq[i].mean().item()}
                            for lo, hi in BINS for i in [(peak >= lo) & (peak < hi)] if i.sum()]
                if n >= max(CHECK): break
        res[key] = log
        for r in log: print(key, r)
    for b in res["bins_noscale_200"]: print(b)
    json.dump(res, open(Path(__file__).resolve().parent / "e4_report" / "e4_1_row_grad_results.json", "w"), indent=1)
