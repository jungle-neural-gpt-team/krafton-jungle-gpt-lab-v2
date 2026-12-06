# -*- coding: utf-8 -*-
"""Day 6: rebuild Day 5 experiment 1-2 (heads x emb grid) with mha_res.

Grid: heads 1/2/4/8/16 x emb 64/128/256/384/512/768, Light, 1,500 steps, seed 0.
mha_res runs are trained here.  Day 5 mha baselines come from the Day 5 JSON;
the 7 cells that are missing there are trained with the same Day 5 MHAOnly
code path into a separate file (the Day 5 files are not modified).

    python experiments/e6_report/e6_exp3_grid.py --stage train
    python experiments/e6_report/e6_exp3_grid.py --stage plot
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
import e4_2_heads as E  # noqa: E402
from e6_day5_rebuild import (  # noqa: E402
    OUT, STEPS, EVAL_EVERY, VAL_BATCHES, configure_plot, load_results, plot_band,
    save_results, train_residual,
)

DIMS = (64, 128, 256, 384, 512, 768)
HEADS = (1, 2, 4, 8, 16)
RES_NAME = "e6_exp3_mha_res.json"
BASE_NAME = "e6_exp3_mha_missing.json"
DAY5 = ROOT / "experiments/e4_2_report/e4_2_results.json"
COLORS = {1: "#e8590c", 2: "#f08c00", 4: "#2a6fdb", 8: "#9c36b5", 16: "#0b7285"}


def day5_runs():
    return json.loads(DAY5.read_text(encoding="utf-8"))["runs"]


def key(d, h, seed=0):
    return f"d{d}_h{h}_kv{h}_s{seed}"


def train_mha(d, h, seed, data):
    """Day 5 MHAOnly 학습 (Day 5와 같은 설정·순서). 분석용 지표는 계산하지 않는다."""
    train_dl, val_batches, _, _ = data
    torch.manual_seed(seed)
    model = E.MHAOnly(d, h, h)
    opt = torch.optim.AdamW(model.parameters(), lr=E.LIGHT_TRAIN["learning_rate"],
                            weight_decay=E.LIGHT_TRAIN["weight_decay"])
    log, step, train_sum, train_n, t_train = [], 0, 0.0, 0, 0.0
    while step < STEPS:
        for x, y in train_dl:
            model.train()
            t0 = time.perf_counter()
            loss = E.loss_of(model, x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), E.LIGHT_TRAIN["grad_clip"])
            opt.step()
            t_train += time.perf_counter() - t0
            step += 1
            train_sum += loss.item()
            train_n += 1
            if step % EVAL_EVERY == 0 or step == 1 or step == STEPS:
                last_train = train_sum / train_n
                train_sum, train_n = 0.0, 0
                model.eval()
                with torch.no_grad():
                    val = sum(E.loss_of(model, vx, vy).item() for vx, vy in val_batches) / len(val_batches)
                log.append({"step": step, "train": round(last_train, 6), "val": round(val, 6)})
                print(f"      mha d{d} h{h} s{seed} {step}/{STEPS}: train={last_train:.4f} val={val:.4f}",
                      flush=True)
            if step >= STEPS:
                break
    last = log[-1]
    return {"d": d, "heads": h, "kv_heads": h, "head_dim": d // h, "seed": seed,
            "params": sum(p.numel() for p in model.parameters()),
            "sec_per_step": t_train / STEPS,
            "kv_cache_per_token": E.LAYERS * h * (d // h) * 2,
            "log": log, "final_val": last["val"], "final_train": last["train"]}


def train_mha_res():
    E.set_scale("light")
    data, _ = E.load_data(VAL_BATCHES)
    res = load_results(RES_NAME)
    todo = [(d, h) for d in DIMS for h in HEADS if f"d{d}_h{h}_s0" not in res["runs"]]
    print(f"mha_res 대상 30개 중 남은 {len(todo)}개", flush=True)
    for i, (d, h) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] mha_res d{d} h{h} s0", flush=True)
        run = train_residual(d, h, 0, data)
        res["runs"][f"d{d}_h{h}_s0"] = run
        save_results(RES_NAME, res)
        print(f"    완료 val={run['final_val']:.4f} train={run['final_train']:.4f} "
              f"{run['sec_per_step']*1000:.1f} ms/step", flush=True)
    res["settings"] = {"scale": "light", "steps": STEPS, "eval_every": EVAL_EVERY,
                      "val_batches": VAL_BATCHES, "seeds": [0], "heads": list(HEADS), "dims": list(DIMS)}
    save_results(RES_NAME, res)


def train_mha_missing():
    E.set_scale("light")
    data, _ = E.load_data(VAL_BATCHES)
    old = day5_runs()
    res = load_results(BASE_NAME)
    need = [(d, h) for d in DIMS for h in HEADS
            if key(d, h) not in old and f"d{d}_h{h}_s0" not in res["runs"]]
    print(f"Day 5에 없는 MHA 기준 {len(need)}개: {need}", flush=True)
    for i, (d, h) in enumerate(need, 1):
        print(f"[{i}/{len(need)}] mha(기준) d{d} h{h} s0", flush=True)
        run = train_mha(d, h, 0, data)
        res["runs"][f"d{d}_h{h}_s0"] = run
        save_results(BASE_NAME, res)
        print(f"    완료 val={run['final_val']:.4f} train={run['final_train']:.4f} "
              f"{run['sec_per_step']*1000:.1f} ms/step", flush=True)
    res["settings"] = {"scale": "light", "steps": STEPS, "eval_every": EVAL_EVERY,
                      "val_batches": VAL_BATCHES, "seeds": [0], "note": "Day 5 JSON에 없는 칸만 같은 MHA 설정으로 학습"}


def get_base(d, h):
    old = day5_runs()
    k = key(d, h)
    if k in old:
        return old[k]
    new = load_results(BASE_NAME)["runs"]
    if f"d{d}_h{h}_s0" in new:
        return new[f"d{d}_h{h}_s0"]
    raise KeyError(f"Day 5 기준 없음: {k}")


def series(d, h):
    res = load_results(RES_NAME)["runs"]
    new = res[f"d{d}_h{h}_s0"]
    base = get_base(d, h)
    return new, base


def plot_all():
    plt = configure_plot()
    import matplotlib.pyplot as plt
    from _figtitle import head, layout

    res = load_results(RES_NAME)["runs"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    xs = list(DIMS)
    mha_res, mha = {"val": {}, "best": {}, "gap": {}}, {"val": {}, "best": {}, "gap": {}}
    for h in HEADS:
        for d in DIMS:
            new, base = series(d, h)
            mha_res["val"].setdefault(h, []).append(new["final_val"])
            mha_res["best"].setdefault(h, []).append(min(e["val"] for e in new["log"]))
            mha_res["gap"].setdefault(h, []).append(new["final_val"] - new["final_train"])
            mha["val"].setdefault(h, []).append(base["log"][-1]["val"])
            mha["best"].setdefault(h, []).append(min(e["val"] for e in base["log"]))
            mha["gap"].setdefault(h, []).append(base["log"][-1]["val"] - base["log"][-1]["train"])

    for ax, title, key_name, ylabel in (
        (axes[0], "마지막 Val loss", "val", "최종 validation loss"),
        (axes[1], "일찍 멈췄다면", "best", "학습 중 최저 validation loss"),
        (axes[2], "외우기 정도", "gap", "최종 val - train"),
    ):
        for h in HEADS:
            vals = mha_res[key_name][h]
            color = COLORS[h]
            ax.plot(xs, vals, color=color, lw=2.2, marker="o", ms=5, label=f"헤드 {h} (mha_res)")
            # Day 5 MHA는 같은 색을 점선·회색으로 흐리게 겹쳐 기준선으로 쓴다.
            ax.plot(xs, mha[key_name][h], color="#868e96", lw=1.4, ls="--", marker="x", ms=4,
                    alpha=0.85, label="Day 5 mha (참고)" if h == 1 else None)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.set(xlabel="emb_dim", ylabel=ylabel, title=title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, ncol=2)
    # 헤드별 최저점을 크게 표시
    for h in HEADS:
        i = mha_res["val"][h].index(min(mha_res["val"][h]))
        axes[0].scatter([DIMS[i]], [mha_res["val"][h][i]], s=180, facecolors="none",
                       edgecolors=COLORS[h], linewidths=1.8, zorder=4)
        axes[0].annotate(f"h{h} @ {DIMS[i]}", (DIMS[i], mha_res["val"][h][i]),
                         textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7,
                         color=COLORS[h])
    best = {h: DIMS[mha_res["val"][h].index(min(mha_res["val"][h]))] for h in HEADS}
    last768 = {h: mha_res["val"][h][-1] for h in HEADS}
    head(fig, "실험 1-2. 잔차+LN에서도 헤드가 많을수록 더 작은 emb에서 꺾일까?",
         f"mha_res 최저 emb: " + ", ".join(f"헤드 {h} {best[h]}" for h in HEADS) +
         f". emb 768 마지막 val: " + " → ".join(f"{last768[h]:.2f}" for h in HEADS) +
         ". (Light, 시드 0)", top=0.78)
    layout(fig)
    path = OUT / "e6_fig10_grid.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("그림 저장:", path)


def write_report():
    res = load_results(RES_NAME)["runs"]
    lines = ["# Day 6 실험 1-2 — 헤드 수 × 임베딩 차원 (mha_res)", "",
             "> **조건:** Light, 헤드 1·2·4·8·16 × emb 64·128·256·384·512·768, 1,500스텝, 시드 0. `mha_res`는 잔차+사전 LayerNorm 모델이고, Day 5 `mha`는 기존 기록(기준). Day 5에 없던 7개 칸은 같은 Day 5 MHA 설정으로 새로 학습해 기준으로 썼다.", "",
             "값은 최종 validation loss다(시드 0 하나).", "",
             "| 헤드 | " + " | ".join(str(d) for d in DIMS) + " |",
             "|---:|" + "---:|" * len(DIMS)]
    for h in HEADS:
        row = []
        for d in DIMS:
            new, _ = series(d, h)
            row.append(f"{new['final_val']:.3f}")
        lines.append(f"| {h} | " + " | ".join(row) + " |")
    lines += ["", "## 헤드별 최저점과 emb 768", "",
              "| 헤드 | mha_res 최저 emb | 그때 val | Day 5 mha 최저 emb | 그때 val | mha_res emb 768 | Day 5 mha emb 768 |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for h in HEADS:
        vals = [series(d, h)[0]["final_val"] for d in DIMS]
        bvals = [series(d, h)[1]["log"][-1]["val"] for d in DIMS]
        i = vals.index(min(vals))
        bi = bvals.index(min(bvals))
        lines.append(f"| {h} | {DIMS[i]} | {min(vals):.3f} | {DIMS[bi]} | {min(bvals):.3f} | "
                     f"{vals[-1]:.3f} | {bvals[-1]:.3f} |")
    lines += ["", "## 읽는 법", ""]
    best = {}
    for h in HEADS:
        vals = [series(d, h)[0]["final_val"] for d in DIMS]
        best[h] = DIMS[vals.index(min(vals))]
    lines.append("- mha_res의 최저 emb: " + ", ".join(f"헤드 {h} {best[h]}" for h in HEADS) + ".")
    lines.append("- emb 768에서는 헤드 1이 가장 낮고 헤드가 많을수록 마지막 val이 높아지는지, 아니면 mha처럼 순위가 뒤집히는지 본다.")
    lines.append("- 가운데 패널(학습 중 최저)은 조기 종료를 가정했을 때, 오른쪽은 Val − Train(마지막)이다.")
    (OUT / "e6_exp3_heads_grid.md").write_text("\n".join(lines), encoding="utf-8")
    print("보고서 저장:", OUT / "e6_exp3_heads_grid.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "plot", "all"], default="all")
    args = ap.parse_args()
    if args.stage in ("train", "all"):
        train_mha_res()
        train_mha_missing()
    if args.stage in ("plot", "all"):
        plot_all()
        write_report()