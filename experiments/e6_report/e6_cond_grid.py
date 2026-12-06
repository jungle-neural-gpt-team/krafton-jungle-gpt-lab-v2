# -*- coding: utf-8 -*-
"""Day 6: LN/잔차 유무에 따른 헤드 x 임베딩 격자 (B: LN만, C: 잔차만).

기존 e6_exp3_grid.py의 mha_res(A: LN+잔차)와 같은 조건에서 B·C만 돌려서,
"차원이 커지면 헤드 1이 유리해지는 이동"이 잔차 때문인지 LN 때문인지 가른다.

    python experiments/e6_report/e6_cond_grid.py --stage train
    python experiments/e6_report/e6_cond_grid.py --stage plot
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import e4_2_heads as E  # noqa: E402
from e6_residual_runner import MultiHeadAttention, LayerNorm  # noqa: E402

DIMS = (64, 128, 256, 384, 512, 768)
HEADS = (1, 2, 4, 8, 16)
STEPS, EVAL_EVERY, VAL_BATCHES = 1500, 100, 25
OUT = Path(__file__).resolve().parent
CACHE = OUT / "e6_cond_runs.json"


class CondMHA(nn.Module):
    """임베딩 -> (LN) -> MHA -> (잔차) -> (LN) -> 출력층.

    shortcut=False: LN만 (B).  ln=False: 잔차만 (C).  둘 다 True: mha_res (A).
    """

    def __init__(self, d, heads, ln=True, shortcut=True):
        super().__init__()
        self.tok_emb = nn.Embedding(E.VOCAB, d)
        self.pos_emb = nn.Embedding(E.CTX, d)
        self.drop_emb = nn.Dropout(E.DROP)
        self.norm = LayerNorm(d) if ln else nn.Identity()
        self.att = None if heads == 0 else MultiHeadAttention(
            d, d, E.CTX, E.DROP, num_heads=heads, qkv_bias=False)
        self.drop_shortcut = nn.Dropout(E.DROP)
        self.final_norm = LayerNorm(d)
        self.out_head = nn.Linear(d, E.VOCAB, bias=False)
        self.ln, self.shortcut = ln, shortcut

    def forward(self, idx):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.drop_emb(self.tok_emb(idx) + self.pos_emb(pos))
        if self.att is not None:
            a = self.att(self.norm(x))
            x = x + self.drop_shortcut(a) if self.shortcut else a
        return self.out_head(self.final_norm(x))


def train_one(d, heads, ln, shortcut, seed, data):
    train_dl, val_batches, _, _ = data
    torch.manual_seed(seed)
    model = CondMHA(d, heads, ln=ln, shortcut=shortcut)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(
        model.parameters(), lr=E.LIGHT_TRAIN["learning_rate"],
        weight_decay=E.LIGHT_TRAIN["weight_decay"])
    best_val, train_sum, train_n, last_train = math.inf, 0.0, 0, math.nan
    log, step, t0 = [], 0, time.perf_counter()
    while step < STEPS:
        for x, y in train_dl:
            model.train()
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), E.LIGHT_TRAIN["grad_clip"])
            opt.step()
            step += 1
            train_sum += loss.item()
            train_n += 1
            if step % EVAL_EVERY == 0 or step == 1 or step == STEPS:
                last_train = train_sum / train_n
                train_sum, train_n = 0.0, 0
                model.eval()
                with torch.no_grad():
                    val = sum(F.cross_entropy(model(vx).flatten(0, 1), vy.flatten()).item()
                              for vx, vy in val_batches) / len(val_batches)
                best_val = min(best_val, val)
                log.append({"step": step, "train": round(last_train, 6), "val": round(val, 6)})
        if step >= STEPS:
            break
    return {"arch": "cond", "d": d, "heads": heads, "ln": ln, "shortcut": shortcut,
            "seed": seed, "steps": STEPS, "params": params,
            "sec_per_step": (time.perf_counter() - t0) / STEPS,
            "final_train": last_train, "final_val": log[-1]["val"], "best_val": best_val,
            "log": log}


def load():
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {"runs": {}}


def save(r):
    CACHE.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")


def train_stage():
    E.set_scale("light")
    data, _ = E.load_data(VAL_BATCHES)
    res = load()
    todo = [(d, h, ln, sc) for d in DIMS for h in HEADS
            for ln, sc in ((True, True), (True, False), (False, True))
            if f"d{d}_h{h}_ln{int(ln)}_sc{int(sc)}_s0" not in res["runs"]]
    print(f"대상 {30*3}개 중 남은 {len(todo)}개", flush=True)
    for i, (d, h, ln, sc) in enumerate(todo, 1):
        key = f"d{d}_h{h}_ln{int(ln)}_sc{int(sc)}_s0"
        print(f"[{i}/{len(todo)}] d{d} h{h} ln={int(ln)} sc={int(sc)}", flush=True)
        run = train_one(d, h, ln, sc, 0, data)
        run["label"] = f"{'A' if ln and sc else 'B' if ln and not sc else 'C'}"
        res["runs"][key] = run
        save(res)
        print(f"    완료 val={run['final_val']:.4f} {run['sec_per_step']*1000:.1f} ms/step", flush=True)
    res["settings"] = {"scale": "light", "steps": STEPS, "eval_every": EVAL_EVERY,
                      "val_batches": VAL_BATCHES, "seeds": [0], "dims": list(DIMS),
                      "heads": list(HEADS),
                      "note": "ln/scint: 1=사용, 0=없음. A=ln+sc, B=ln만, C=sc만"}
    save(res)


def plot_stage():
    res = load()["runs"]

    def get(d, h, ln, sc):
        return res.get(f"d{d}_h{h}_ln{int(ln)}_sc{int(sc)}_s0", {}).get("final_val")

    lines = ["# Day 6 실험 1-2b — LN/잔차 유무에 따른 헤드 수 이동", "",
             "> **조건:** Light, 1,500스텝, 시드 0. A=LN+잔차, B=LN만, C=잔차만. "
             "최종 validation loss.", "",
             "| 헤드 | " + " | ".join(f"emb {d} ({'A'/'B'/'C'})" for d in DIMS) + " |",
             "|---:|" + "---:|" * (3 * len(DIMS)) + "|"]
    for h in HEADS:
        cells = []
        for d in DIMS:
            for ln, sc in ((True, True), (True, False), (False, True)):
                v = get(d, h, ln, sc)
                cells.append(f"{v:.3f}" if v is not None else "-")
        lines.append(f"| {h} | " + " | ".join(cells) + " |")

    def flip(ln, sc):
        for d in DIMS:
            col = {h: get(d, h, ln, sc) for h in HEADS}
            if all(v is not None for v in col.values()) and min(col, key=col.get) == 1:
                return d
        return None

    lines += ["", "| 조건 | 헤드 1이 최저로 뒤집히는 emb |", "|---:|---:|"]
    for label, ln, sc in (("A. LN+잔차", True, True), ("B. LN만", True, False),
                         ("C. 잔차만", False, True)):
        f = flip(ln, sc)
        lines.append(f"| {label} | {f if f else '범위 안 없음'} |")
    lines += ["", "헤드 1이 최저로 바뀌는 지점이 A→B/C에서 어떻게 움직인지가 이 실험의 답이다.",
              "", "전체 값: `e6_cond_runs.json`"]
    (OUT / "e6_cond_grid.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("보고서 저장:", OUT / "e6_cond_grid.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "plot", "all"], default="all")
    a = ap.parse_args()
    if a.stage in ("train", "all"):
        train_stage()
    if a.stage in ("plot", "all"):
        plot_stage()