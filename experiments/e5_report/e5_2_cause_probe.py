# -*- coding: utf-8 -*-
"""e5_2 원인 측정: 잔차가 없으면 왜 지금 토큰을 잃나.

구조 none(어텐션만)과 res_ln(잔차+LN)을 e5_2_shortcut_gain.py와 같은 조건으로 학습한 뒤,
출력층 직전 벡터 h_t(최종 LN 앞)에 대해 위치별로 잰다.
  self_w   : 어텐션이 지금 토큰 자신에게 준 가중치 a_tt (헤드 평균). 작을수록 많이 섞임
  probe    : h_t만 보고 지금 토큰이 무엇인지 맞히는 선형 분류기의 정확도 (train 토큰으로 학습, 검증에서 평가)
             -> h_t 안에 지금 토큰 정보가 남아 있는지
  norm     : h_t의 크기 (위치마다 벡터 모양이 얼마나 다른지)
  cos_mean : h_t와 '전체 평균 h'의 코사인 (출력층이 익숙한 모양과 얼마나 비슷한지)

    python experiments/e5_report/e5_2_cause_probe.py            # 시드 0, 약 3~4분
    python experiments/e5_report/e5_2_cause_probe.py --seeds 0 1 2
결과: experiments/e5_report/e5_2_cause_probe.json
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e5_2_shortcut_gain as G  # noqa: E402

E = G.E
OUT = HERE / "e5_2_cause_probe.json"


@torch.no_grad()
def inside(m, x):
    """h(최종 LN 앞, B,T,D)와 자기 가중치 a_tt(B,T) 반환"""
    h0 = m.drop(m.tok(x) + m.pos(torch.arange(x.shape[1])))
    ctx, w = m.mix(m.norm(h0), return_attention_weights=True)
    h = h0 + ctx if m.arch in ("res", "res_ln") else ctx
    self_w = torch.diagonal(w.mean(1), dim1=-2, dim2=-1)       # (B, T)
    return h, self_w


def collect(m, batches):
    H, S, X = [], [], []
    for x, _ in batches:
        h, s = inside(m, x)
        H.append(h); S.append(s); X.append(x)
    return torch.cat(H), torch.cat(S), torch.cat(X)


def probe_acc(Htr, Xtr, Hva, Xva, steps=400):
    torch.manual_seed(0)
    D = Htr.shape[-1]
    mu, sd = Htr.reshape(-1, D).mean(0), Htr.reshape(-1, D).std(0) + 1e-6
    lin = nn.Linear(D, E.VOCAB)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2)
    a, y = ((Htr - mu) / sd).reshape(-1, D), Xtr.reshape(-1)
    for _ in range(steps):
        loss = F.cross_entropy(lin(a), y)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = lin((Hva - mu) / sd).argmax(-1)               # (N, T)
    return (pred == Xva).float().mean(0).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--probe-batches", type=int, default=40)
    a = ap.parse_args()
    E.set_scale("light")
    data, _ = E.load_data(25)
    train_dl, val = data[0], data[1]
    probe_train = []
    for i, b in enumerate(train_dl):
        if i >= a.probe_batches:
            break
        probe_train.append(b)
    store = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"runs": {}}
    for s in a.seeds:
        for arch in ("none", "res_ln"):
            key = f"{arch}_s{s}"
            if key in store["runs"]:
                continue
            m = G.train(arch, s, train_dl).eval()
            Htr, _, Xtr = collect(m, probe_train)
            Hva, Sva, Xva = collect(m, val)
            mean_h = Hva.reshape(-1, Hva.shape[-1]).mean(0)
            store["runs"][key] = {
                "self_w": Sva.mean(0).tolist(),
                "probe": probe_acc(Htr, Xtr, Hva, Xva),
                "norm": Hva.norm(dim=-1).mean(0).tolist(),
                "cos_mean": F.cosine_similarity(Hva, mean_h.expand_as(Hva), dim=-1).mean(0).tolist(),
            }
            OUT.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
            r = store["runs"][key]
            print(f"{key}: a_tt 위치0/10/60 {r['self_w'][0]:.2f}/{r['self_w'][10]:.2f}/{r['self_w'][60]:.2f}  "
                  f"probe {r['probe'][0]:.2f}/{r['probe'][10]:.2f}/{r['probe'][60]:.2f}  "
                  f"norm {r['norm'][0]:.1f}/{r['norm'][10]:.1f}/{r['norm'][60]:.1f}", flush=True)
    print("저장:", OUT)


if __name__ == "__main__":
    main()
