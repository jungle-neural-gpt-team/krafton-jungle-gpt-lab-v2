# Day 6 블록 수 스윕: Light, emb 256, head 16, 1/2/3 블록
#
# 기존 e6_residual_runner.UserBlockGPT는 n_layers=1로 하드코딩돼 있어서,
# 같은 구조를 n_layers만 바꿔 비교할 수 있도록 동일 구조의 BlockGPT를 만든다.
# 학습/평가 설정은 e6_cond_grid와 동일하게 1,500 steps, eval 100, val 25 batch.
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

import e4_2_heads as e4  # noqa: E402
from model import LayerNorm, TransformerBlock  # noqa: E402


class ZeroAttention(nn.Module):
    """E5의 h0(no attention) 통제와 같은 역할: attention 경로만 0으로 둔다."""
    def forward(self, x):
        return torch.zeros_like(x)


class BlockGPT(nn.Module):
    def __init__(self, d, heads, n_layers):
        super().__init__()
        cfg = {
            "vocab_size": e4.VOCAB,
            "context_length": e4.CTX,
            "emb_dim": d,
            "n_heads": max(1, heads),
            "n_layers": n_layers,
            "drop_rate": e4.DROP,
            "qkv_bias": False,
        }
        self.tok_emb = nn.Embedding(e4.VOCAB, d)
        self.pos_emb = nn.Embedding(e4.CTX, d)
        self.drop_emb = nn.Dropout(e4.DROP)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(n_layers)])
        if heads == 0:
            # E5 userblock h0와 동일하게 각 블록의 attention만 제거한다.
            for block in self.blocks:
                block.att = ZeroAttention()
        self.final_norm = LayerNorm(d)
        self.out_head = nn.Linear(d, e4.VOCAB, bias=False)

    def forward(self, idx):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.drop_emb(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        return self.out_head(self.final_norm(x))


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    losses = [F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
              for x, y in batches]
    return sum(losses) / len(losses)


def train_one(d, heads, n_layers, seed, data, steps, eval_every):
    train_dl, val_batches, _, _ = data
    torch.manual_seed(seed)
    model = BlockGPT(d, heads, n_layers)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=e4.LIGHT_TRAIN["learning_rate"],
        weight_decay=e4.LIGHT_TRAIN["weight_decay"],
    )
    best_val = math.inf
    val_log = []
    interval_loss = 0.0
    interval_n = 0
    last_train = math.nan
    start = time.perf_counter()
    step = 0
    while step < steps:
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
            if step % eval_every == 0 or step == 1 or step == steps:
                last_train = interval_loss / interval_n
                interval_loss, interval_n = 0.0, 0
                v = evaluate(model, val_batches)
                val_log.append({"step": step, "val": round(v, 6),
                                "train": round(last_train, 6)})
                best_val = min(best_val, v)
                if step % 300 == 0 or step == steps:
                    print(f"    L{n_layers} s{seed} step {step}/{steps}: "
                          f"train {last_train:.4f}, val {v:.4f}", flush=True)
            if step >= steps:
                break
    elapsed = time.perf_counter() - start
    return {
        "arch": "blockgpt",
        "scale": "light",
        "emb_dim": d,
        "heads": heads,
        "n_layers": n_layers,
        "seed": seed,
        "steps": steps,
        "params": params,
        "final_val": val_log[-1]["val"],
        "best_val": round(best_val, 6),
        "final_train": round(last_train, 6),
        "ms_per_step": round(elapsed * 1000 / steps, 3),
        "val_log": val_log,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[256])
    ap.add_argument("--heads", type=int, nargs="+", default=[16])
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--val-batches", type=int, default=25)
    ap.add_argument("--out", default=str(HERE / "e6_block_runs.json"))
    a = ap.parse_args()

    e4.set_scale("light")
    data, _ = e4.load_data(a.val_batches)
    out_path = Path(a.out)
    store = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"runs": {}}
    todo = [(d, h, L, s) for d in a.dims for h in a.heads for L in a.layers for s in a.seeds
            if f"d{d}_h{h}_L{L}_s{s}" not in store["runs"]]
    print(f"대상 {len(a.dims) * len(a.heads) * len(a.layers) * len(a.seeds)}개 중 남은 {len(todo)}개", flush=True)
    for i, (d, h, L, s) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] d{d} h{h} L{L} s{s}", flush=True)
        run = train_one(d, h, L, s, data, a.steps, a.eval_every)
        run["key"] = f"d{d}_h{h}_L{L}_s{s}"
        store["runs"][run["key"]] = run
        out_path.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"    완료 val={run['final_val']:.4f} "
              f"{run['ms_per_step']:.1f} ms/step", flush=True)

    print("\n=== 요약 ===", flush=True)
    for d in a.dims:
        for h in a.heads:
            print(f"d{d} h{h}:", flush=True)
            for L in a.layers:
                vals = [store["runs"][f"d{d}_h{h}_L{L}_s{s}"]["final_val"]
                        for s in a.seeds if f"d{d}_h{h}_L{L}_s{s}" in store["runs"]]
                if vals:
                    print(f"  L{L}: mean={sum(vals)/len(vals):.4f} min={min(vals):.4f} "
                          f"max={max(vals):.4f} n={len(vals)}", flush=True)
    print("저장:", out_path, flush=True)


if __name__ == "__main__":
    main()
