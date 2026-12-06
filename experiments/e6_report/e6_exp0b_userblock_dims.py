# -*- coding: utf-8 -*-
"""Day 6 실험 0b — `userblock`의 "헤드 수 무의미"가 다른 임베딩 차원에서도 유지되나?

실험 0은 emb 128에서만 `userblock`(잔차+LN+FFN)을 쟀고, 거기서 헤드 0·1·4·16의
최종 val이 거의 같았다. 그 관찰이 차원을 키워도 유지되는지 보려고 emb 256·384에서
어텐션 없음(헤드 0)과 헤드 16만 비교한다. 헤드 1·4는 실험 0에서 이미 중간값이었다.

조건은 실험 0과 같다: Light, 1,500스텝, eval 100스텝마다, val 배치 25개, 시드 0·1·2.
한 셀이 끝날 때마다 JSON에 저장하고, 이미 있는 키는 건너뛴다.

    python experiments/e6_report/e6_exp0b_userblock_dims.py
"""
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(OUT))          # 형제 모듈(e6_residual_runner) import용

import e4_2_heads as e4  # noqa: E402
from e6_residual_runner import UserBlockGPT, evaluate  # noqa: E402

RESULTS = OUT / "e6_exp0b_userblock_dims.json"
REPORT = OUT / "e6_exp0b_userblock_dims.md"
EXP0 = OUT / "e6_residual_results.json"

DIMS = (256, 384)
HEADS = (0, 16)
SEEDS = (0, 1, 2)
STEPS = 1500
EVAL_EVERY = 100
VAL_BATCHES = 25


def train_userblock(d, heads, seed, data):
    """실험 0의 train_one과 같은 루프. emb 차원만 인자로 받는다."""
    train_dl, val_batches = data[0], data[1]
    torch.manual_seed(seed)
    model = UserBlockGPT(d, heads)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=e4.LIGHT_TRAIN["learning_rate"],
                            weight_decay=e4.LIGHT_TRAIN["weight_decay"])
    best_val = math.inf
    val_log = []
    interval_loss, interval_n = 0.0, 0
    last_train = math.nan
    start = time.perf_counter()
    step = 0
    while step < STEPS:
        for x, y in train_dl:
            model.train()
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), e4.LIGHT_TRAIN["grad_clip"])
            opt.step()
            step += 1
            interval_loss += loss.item()
            interval_n += 1
            if step % EVAL_EVERY == 0 or step == 1 or step == STEPS:
                last_train = interval_loss / interval_n
                interval_loss, interval_n = 0.0, 0
                v = evaluate(model, val_batches)
                val_log.append({"step": step, "val": round(v, 6),
                                "train": round(last_train, 6)})
                best_val = min(best_val, v)
                if step == STEPS or step % 300 == 0:
                    print(f"    userblock d{d} h{heads} s{seed} {step}/{STEPS}: "
                          f"train={last_train:.4f} val={v:.4f}", flush=True)
            if step >= STEPS:
                break
    elapsed = time.perf_counter() - start
    return {
        "arch": "userblock", "scale": "light", "d": d, "heads": heads, "seed": seed,
        "steps": STEPS, "params": params,
        "final_val": val_log[-1]["val"], "best_val": round(best_val, 6),
        "final_train": round(last_train, 6),
        "sec_per_step": round(elapsed / STEPS, 6),
        "val_log": val_log,
    }


def load_store():
    if RESULTS.exists():
        return json.loads(RESULTS.read_text(encoding="utf-8"))
    return {"runs": {}, "settings": {}}


def save_store(store):
    RESULTS.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")


def train_all():
    e4.set_scale("light")
    data, _ = e4.load_data(VAL_BATCHES)
    store = load_store()
    todo = [(d, h, s) for d in DIMS for h in HEADS for s in SEEDS
            if f"d{d}_h{h}_s{s}" not in store["runs"]]
    print(f"userblock 대상 {len(DIMS) * len(HEADS) * len(SEEDS)}개 중 남은 {len(todo)}개", flush=True)
    for i, (d, h, s) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] userblock d{d} h{h} s{s}", flush=True)
        run = train_userblock(d, h, s, data)
        store["runs"][f"d{d}_h{h}_s{s}"] = run
        store["settings"] = {"scale": "light", "steps": STEPS, "eval_every": EVAL_EVERY,
                             "val_batches": len(data[1]), "seeds": list(SEEDS),
                             "dims": list(DIMS), "heads": list(HEADS),
                             "timing": "학습 구간만(평가 제외하지 않음: 루프 전체 경과)"}
        save_store(store)
        print(f"    완료 val={run['final_val']:.4f} train={run['final_train']:.4f} "
              f"{run['sec_per_step'] * 1000:.1f} ms/step", flush=True)


def stats(vals):
    return sum(vals) / len(vals), min(vals), max(vals)


def write_report():
    store = load_store()["runs"]
    exp0 = json.loads(EXP0.read_text(encoding="utf-8"))["runs"]

    def vals(d, h):
        if d == 128:
            return [exp0[k]["final_val"] for s in SEEDS
                    if (k := f"userblock_light_h{h}_s{s}") in exp0]
        return [store[k]["final_val"] for s in SEEDS
                if (k := f"d{d}_h{h}_s{s}") in store]

    dims = (128,) + DIMS
    lines = ["# Day 6 실험 0b — `userblock`의 \"헤드 수 무의미\"는 차원을 키워도 유지되나?", "",
             "> **조건:** Light, 1,500스텝, 시드 0·1·2. `userblock`은 직접 구현한 "
             "`TransformerBlock`(잔차+LayerNorm+FFN) 1개다. emb 128은 실험 0 값을 "
             "재사용하고, emb 256·384를 새로 학습했다. 헤드 0은 어텐션 출력을 0으로 "
             "두어 FFN·잔차만 남긴 모델이다.", "",
             "값은 최종 validation loss, 시드 평균 [최솟값–최댓값]이다.", "",
             "| emb | 헤드 0 (어텐션 없음) | 헤드 16 | 차이 | 시드 범위 |",
             "|---:|---:|---:|---:|:--|"]
    rows = []
    for d in dims:
        v0, v16 = vals(d, 0), vals(d, 16)
        if not v0 or not v16:
            continue
        m0, lo0, hi0 = stats(v0)
        m16, lo16, hi16 = stats(v16)
        overlap = not (hi0 < lo16 or hi16 < lo0)
        rows.append((d, m0, m16, overlap))
        lines.append(f"| {d} | {m0:.3f} [{lo0:.3f}–{hi0:.3f}] | "
                     f"{m16:.3f} [{lo16:.3f}–{hi16:.3f}] | {m16 - m0:+.3f} | "
                     f"{'겹침' if overlap else '겹치지 않음'} |")

    lines += ["", "## 관찰", ""]
    if rows:
        same = [d for d, _, _, ov in rows if ov]
        diff = [(d, m0, m16) for d, m0, m16, ov in rows if not ov]
        if same:
            lines.append("- 시드 범위가 겹치는 차원: emb " +
                         "·".join(str(d) for d in same) +
                         ". 이 차원에서는 어텐션을 빼도 최종 val 차이를 단정할 수 없다.")
        for d, m0, m16 in diff:
            better = "헤드 16" if m16 < m0 else "어텐션 없음"
            lines.append(f"- emb {d}에서는 시드 범위가 겹치지 않고 {better}가 "
                         f"{abs(m16 - m0):.3f} 낮다.")
        lines.append("")
        lines.append("`mha_res`(FFN 없음)에서는 같은 구간에서 헤드를 늘릴 때 val이 꾸준히 "
                     "내려갔다. FFN을 넣으면 그 이득이 사라지는지, 아니면 차원에 따라 "
                     "다시 나타나는지가 이 표의 쟁점이다.")
    lines += ["", "## 한계", "",
              "- 헤드 1·4는 돌리지 않았다. 실험 0에서 두 값이 헤드 0과 16 사이였기 때문이며, "
              "다른 차원에서도 그런지는 확인하지 않았다.",
              "- 블록은 1층이다. 층을 쌓으면 어텐션 기여가 달라질 수 있다.",
              "- 검증 분할은 하나다.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("보고서 저장:", REPORT)


if __name__ == "__main__":
    train_all()
    write_report()
