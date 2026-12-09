# -*- coding: utf-8 -*-
"""e5_2: 셀프 어텐션은 어디서 돕고, 숏컷(잔차)은 무슨 역할을 하나.

기준 모델("앞을 못 보는 모델") = 임베딩 -> 최종 LN -> 출력층. 지금 토큰 하나만 보고 다음 토큰을 맞힌다.
비교 구조 (모두 1층, d128, 헤드 16, 최종 LN 공통):
  none     : x -> MHA(x)                     (Day 5형: 잔차·LN 없음)
  ln       : x -> MHA(LN(x))                 (LN만)
  res      : x -> x + MHA(x)                 (잔차만)
  res_ln   : x -> x + MHA(LN(x))             (잔차+LN, Day 6형)
  gru      : x -> x + GRU(LN(x))             (참고: 어텐션 대신 RNN)
도움 = (기준 모델의 토큰 손실) - (비교 모델의 토큰 손실). 양수면 앞 문맥을 보는 쪽이 더 잘 맞힘.
exp(도움) = 정답 확률 배수.

집계(검증 토큰 전체):
  by_pos        : 창 안 위치 t (= 볼 수 있는 앞 토큰 수). 창은 128토큰씩 자른 것이라 위치 0은 리뷰 시작이 아님.
  by_review_pos : 리뷰 시작(줄바꿈) 이후 몇 번째인지. 0 = 줄바꿈 직후 리뷰 첫 토큰을 맞히는 중.
                  창 안에 줄바꿈이 없어 리뷰 시작을 모르면 제외.
  by_kind       : 정답 토큰 종류별 (공백/단어 첫 조각/단어 안 조각/문장부호/자모/숫자)

    python experiments/e5_report/e5_2_shortcut_gain.py              # 시드 0 1 2, 구조 전부
    python experiments/e5_report/e5_2_shortcut_gain.py --seeds 0 --archs none res_ln   # 일부만
결과: experiments/e5_report/e5_2_shortcut_gain.json (실행마다 저장, 다시 돌리면 끝난 것은 건너뜀)
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "e6_report"))
sys.path.insert(0, str(ROOT / "src"))
import e4_2_heads as E  # noqa: E402
from attention import MultiHeadAttention  # noqa: E402
from model import LayerNorm  # noqa: E402

OUT = HERE / "e5_2_shortcut_gain.json"
STEPS, D, HEADS = 1500, 128, 16
ARCHS = ("base", "none", "ln", "res", "res_ln", "gru")
MAX_REVIEW_POS = 64


class Net(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.arch = arch
        self.tok = nn.Embedding(E.VOCAB, D)
        self.pos = nn.Embedding(E.CTX, D)
        self.drop = nn.Dropout(E.DROP)
        self.norm = LayerNorm(D) if arch in ("ln", "res_ln", "gru") else nn.Identity()
        if arch == "gru":
            self.mix = nn.GRU(D, D, batch_first=True)
        elif arch != "base":
            self.mix = MultiHeadAttention(D, D, E.CTX, E.DROP, num_heads=HEADS, qkv_bias=False)
        self.drop_mix = nn.Dropout(E.DROP)
        self.final_norm = LayerNorm(D)
        self.head = nn.Linear(D, E.VOCAB, bias=False)

    def forward(self, idx):
        x = self.drop(self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device)))
        if self.arch != "base":
            h = self.norm(x)
            y = self.mix(h)[0] if self.arch == "gru" else self.mix(h)
            x = x + self.drop_mix(y) if self.arch in ("res", "res_ln", "gru") else y
        return self.head(self.final_norm(x))


def kind(t):
    s = t.strip()
    if not s:
        return "공백"
    if all(c in ".,!?~…;:'\"()-^" for c in s):
        return "문장부호"
    if all("ㄱ" <= c <= "ㅣ" for c in s):
        return "자모 (ㅋㅋ, ㅠㅠ)"
    if s.isdigit():
        return "숫자"
    return "단어 첫 조각" if t.startswith(" ") else "단어 안 조각"


def train(arch, seed, train_dl):
    torch.manual_seed(seed)
    m = Net(arch)
    opt = torch.optim.AdamW(m.parameters(), lr=E.LIGHT_TRAIN["learning_rate"],
                            weight_decay=E.LIGHT_TRAIN["weight_decay"])
    step = 0
    while step < STEPS:
        for x, y in train_dl:
            m.train()
            loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), E.LIGHT_TRAIN["grad_clip"])
            opt.step()
            step += 1
            if step >= STEPS:
                break
    return m.eval()


@torch.no_grad()
def token_losses(m, val):
    return torch.cat([F.cross_entropy(m(x).transpose(1, 2), y, reduction="none") for x, y in val])


def summarize(loss, X, Y, tok, nl_ids):
    N, T = loss.shape
    by_pos = loss.mean(0).tolist()
    # 리뷰 시작 이후 위치
    rsum, rcnt = [0.0] * MAX_REVIEW_POS, [0] * MAX_REVIEW_POS
    is_nl = torch.isin(X, torch.tensor(sorted(nl_ids)))
    for n in range(N):
        last = None
        for t in range(T):
            if is_nl[n, t]:
                last = t
            if last is None:
                continue
            r = t - last
            if r < MAX_REVIEW_POS:
                rsum[r] += loss[n, t].item(); rcnt[r] += 1
    by_review = [{"loss": (rsum[r] / rcnt[r]) if rcnt[r] else None, "n": rcnt[r]} for r in range(MAX_REVIEW_POS)]
    ks = defaultdict(list)
    for t_id, l in zip(Y.flatten().tolist(), loss.flatten().tolist()):
        ks[kind(tok.decode([t_id]))].append(l)
    by_kind = {k: {"n": len(v), "loss": sum(v) / len(v)} for k, v in ks.items()}
    return {"mean": loss.mean().item(), "by_pos": by_pos, "by_review_pos": by_review, "by_kind": by_kind}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--archs", nargs="+", default=list(ARCHS[1:]), choices=ARCHS[1:])
    ap.add_argument("--steps", type=int, default=1500, help="시험용으로 줄일 때만")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    global STEPS
    STEPS = a.steps
    out = Path(a.out)

    E.set_scale("light")
    data, _ = E.load_data(25)
    train_dl, val = data[0], data[1]
    tok = E.BPETokenizer().load(ROOT / E.LIGHT_DATA["vocab_path"])
    nl_ids = {i for i in range(E.VOCAB) if "\n" in tok.decode([i])}
    X = torch.cat([x for x, _ in val]); Y = torch.cat([y for _, y in val])
    print(f"검증 토큰 {Y.numel():,}개, 줄바꿈 토큰 id {sorted(nl_ids)}", flush=True)

    store = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"runs": {}}
    store["config"] = {"steps": STEPS, "d": D, "heads": HEADS, "data": "light",
                       "val_tokens": Y.numel(), "newline_ids": sorted(nl_ids)}
    todo = [(arch, s) for s in a.seeds for arch in ["base"] + a.archs if f"{arch}_s{s}" not in store["runs"]]
    print(f"남은 실행 {len(todo)}개", flush=True)
    for i, (arch, s) in enumerate(todo, 1):
        t0 = time.perf_counter()
        m = train(arch, s, train_dl)
        res = summarize(token_losses(m, val), X, Y, tok, nl_ids)
        res["params"] = sum(p.numel() for p in m.parameters())
        res["sec"] = round(time.perf_counter() - t0, 1)
        store["runs"][f"{arch}_s{s}"] = res
        out.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
        base = store["runs"].get(f"base_s{s}")
        g = f"  도움 평균 {base['mean'] - res['mean']:+.3f}, 위치0 {base['by_pos'][0] - res['by_pos'][0]:+.3f}" \
            if base and arch != "base" else ""
        print(f"[{i}/{len(todo)}] {arch} s{s}: loss {res['mean']:.4f} ({res['sec']}s){g}", flush=True)
    print("저장:", out)


if __name__ == "__main__":
    main()
