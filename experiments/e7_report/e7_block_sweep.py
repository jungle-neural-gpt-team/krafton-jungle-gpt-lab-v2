# Day 7 블록 수 실험: Light, d=128, heads=4, n_layers = 1/2/4/8/12
# 실제 `src/model.GPTModel`과 `src/train.calc_loss_batch`를 사용한다.
# 학습 설정: Light (batch 8, lr 3e-4, AdamW, wd 0.1, clip 1.0, drop 0.1)
# 평가는 val 배치 25개, 100 step마다. train-eval loss는 고정 train 배치 1개로 잰다.

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(HERE))

import e4_2_heads as e4  # noqa: E402
from configs import LIGHT_CONFIG, LIGHT_TRAIN  # noqa: E402
from model import GPTModel  # noqa: E402
from train import calc_loss_batch  # noqa: E402


@torch.no_grad()
def eval_loss(model, batches, device):
    model.eval()
    return sum(calc_loss_batch(x, y, model, device).item() for x, y in batches) / len(batches)


def run_one(n_layers, seed, data, device, steps, eval_every, emb_dim, heads):
    train_dl, val_batches, _, _ = data
    # 평가용 고정 train 배치 하나. dropout이 꺼진 eval 모드에서 잰다.
    train_eval_batch = next(iter(train_dl))
    torch.manual_seed(seed)
    if device.type == "mps":
        torch.mps.manual_seed(seed)
    model = GPTModel({**LIGHT_CONFIG, "n_layers": n_layers,
                      "emb_dim": emb_dim, "n_heads": heads}).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=LIGHT_TRAIN["learning_rate"],
        weight_decay=LIGHT_TRAIN["weight_decay"],
    )
    best_val = math.inf
    best_step = 0
    val_log = []
    step = 0
    start = time.perf_counter()
    while step < steps:
        for x, y in train_dl:
            model.train()
            loss = calc_loss_batch(x, y, model, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), LIGHT_TRAIN["grad_clip"])
            opt.step()
            step += 1
            if step % eval_every == 0 or step == 1 or step == steps:
                v = eval_loss(model, val_batches, device)
                t = calc_loss_batch(*train_eval_batch, model, device).item()
                val_log.append({"step": step, "val": round(v, 6), "train": round(t, 6)})
                if v < best_val:
                    best_val = v
                    best_step = step
                if step % 300 == 0 or step == steps:
                    print(f"    L{n_layers} s{seed} step {step}/{steps}: "
                          f"train {t:.4f}, val {v:.4f}", flush=True)
    elapsed = time.perf_counter() - start
    return {
        "arch": "blockgpt_light",
        "scale": "light",
        "emb_dim": LIGHT_CONFIG["emb_dim"],
        "heads": LIGHT_CONFIG["n_heads"],
        "n_layers": n_layers,
        "seed": seed,
        "steps": steps,
        "params": params,
        "final_val": round(val_log[-1]["val"], 6),
        "best_val": round(best_val, 6),
        "best_step": best_step,
        "final_train": round(val_log[-1]["train"], 6),
        "ms_per_step": round(elapsed * 1000 / steps, 3),
        "val_log": val_log,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 2, 4, 8, 12])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--emb-dim", type=int, default=LIGHT_CONFIG["emb_dim"])
    ap.add_argument("--heads", type=int, default=LIGHT_CONFIG["n_heads"])
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--val-batches", type=int, default=25)
    ap.add_argument("--out", default=str(HERE / "e7_block_runs.json"))
    a = ap.parse_args()

    e4.set_scale("light")
    data, _ = e4.load_data(a.val_batches)
    print(f"train batches/epoch: {len(data[0])}, val batches: {len(data[1])}", flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device={device}", flush=True)

    out_path = Path(a.out)
    store = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"runs": {}}
    prefix = f"d{a.emb_dim}_h{a.heads}"
    todo = [(L, s) for L in a.layers for s in a.seeds
            if f"{prefix}_L{L}_s{s}" not in store["runs"]]
    print(f"대상 {len(a.layers) * len(a.seeds)}개 중 남은 {len(todo)}개", flush=True)

    for i, (L, s) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] L{L} s{s}", flush=True)
        run = run_one(L, s, data, device, a.steps, a.eval_every,
                      a.emb_dim, a.heads)
        run["key"] = f"{prefix}_L{L}_s{s}"
        store["runs"][run["key"]] = run
        out_path.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"    완료 L{L} s{s}: best={run['best_val']:.4f} "
              f"final={run['final_val']:.4f} {run['ms_per_step']:.1f} ms/step", flush=True)

    print(f"\n=== 요약 ({prefix}) ===", flush=True)
    for L in a.layers:
        vals = [store["runs"][f"{prefix}_L{L}_s{s}"]["final_val"]
                for s in a.seeds if f"{prefix}_L{L}_s{s}" in store["runs"]]
        if vals:
            print(f"  L{L}: mean={sum(vals)/len(vals):.4f} min={min(vals):.4f} "
                  f"max={max(vals):.4f} n={len(vals)}", flush=True)
    print("저장:", out_path, flush=True)


if __name__ == "__main__":
    main()
