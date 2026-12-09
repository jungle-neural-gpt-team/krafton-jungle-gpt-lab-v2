# -*- coding: utf-8 -*-
"""
LayerNorm vs RMSNorm 사전 학습 비교 + 숏컷으로 쌓인 값의 평균 성분 측정.

질문
  1) 평균을 빼지 않는 RMSNorm으로 바꿔도 사전 학습 val loss가 같은가?
  2) 블록을 지날수록 숏컷으로 더해진 값(각 정규화 층의 입력)에 평균 성분이 얼마나 쌓이는가?
     LayerNorm은 이 평균을 빼고, RMSNorm은 그대로 둔다.

설정은 e8_tune_finetune.py pretrain과 같다.
  Light 10만 자 · 차원 384 · 블록 8 · 헤드 4 · 배치 8 · AdamW lr 3e-4 · wd 0.1 · clip 1.0 · dropout 0.1
  25 step마다 val 전체 평가, 6번 연속 안 좋아지면 멈춤, 최저 지점 가중치로 측정.

과제 파일(src/model.py)은 고치지 않는다. 모델을 만든 뒤 LayerNorm 모듈만 RMSNorm으로 바꿔 끼운다.
  바꾸는 곳: 블록마다 norm1(어텐션 앞), norm2(FFN 앞), 마지막 final_norm

측정값 (val 배치에서, 정규화 층에 들어가는 벡터 x 하나당 C개 값 기준)
  평균 성분 비율 = (x의 평균)² / (x²의 평균)
    0이면 평균이 없고(가운데가 0), 1이면 모든 값이 같은 수(평균뿐).
    LayerNorm이 빼는 양이 x 전체 크기의 몇 %인지와 같다.
  크기(RMS)     = √(x²의 평균)   숏컷으로 더해지며 커지는지 본다.

실행 (저장소 루트에서, 맥 MPS로 변형 하나에 3~5분):
    python experiments/e8_report/e8_norm_compare.py
    python experiments/e8_report/e8_norm_compare.py --seeds 0 1      # 시드 흔들림까지
결과:
    experiments/e8_report/e8_norm_compare.json
    experiments/e8_report/e8_norm_compare.png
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
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "optimized"))   # 빠른 BPE 인코딩 (과제 코드 밖)

from configs import LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN  # noqa: E402
from dataset import create_dataloader_v1  # noqa: E402
from model import GPTModel, LayerNorm  # noqa: E402
from train import calc_loss_batch  # noqa: E402

CFG = {**LIGHT_CONFIG, "emb_dim": 384, "n_layers": 8, "n_heads": 4}


class RMSNorm(nn.Module):
    """scale * x / √(mean(x²) + eps).  평균을 빼지 않고, shift도 없다."""

    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return self.scale * x / rms


def build(norm, seed, device):
    torch.manual_seed(seed)
    model = GPTModel(CFG)                         # 초기 가중치는 두 변형이 같다 (정규화 층 제외)
    if norm == "rmsnorm":
        for blk in model.trf_blocks:
            blk.norm1 = RMSNorm(CFG["emb_dim"])
            blk.norm2 = RMSNorm(CFG["emb_dim"])
        model.final_norm = RMSNorm(CFG["emb_dim"])
    return model.to(device)


def norm_layers(model):
    """(이름, 모듈) 목록. 순서 = 모델 안에서 지나가는 순서."""
    out = []
    for i, blk in enumerate(model.trf_blocks):
        out += [(f"블록{i + 1} 어텐션 앞", blk.norm1), (f"블록{i + 1} FFN 앞", blk.norm2)]
    out.append(("final_norm", model.final_norm))
    return out


@torch.no_grad()
def val_loss(model, loader, device):
    model.eval()
    tot = sum(calc_loss_batch(x, y, model, device).item() for x, y in loader) / len(loader)
    model.train()
    return tot


@torch.no_grad()
def measure(model, loader, device, max_batches=10):
    """각 정규화 층의 입력에서 평균 성분 비율과 RMS를 잰다 (토큰 평균)."""
    model.eval()
    layers = norm_layers(model)
    acc = {name: {"share": 0.0, "rms": 0.0, "n": 0} for name, _ in layers}
    hooks = []
    for name, mod in layers:
        def hook(_m, inp, name=name):
            x = inp[0].float()                                  # (B, T, C)
            ms = (x * x).mean(-1)                               # x²의 평균
            mean = x.mean(-1)
            share = (mean * mean) / ms.clamp_min(1e-12)         # 평균² / x²의 평균
            acc[name]["share"] += share.sum().item()
            acc[name]["rms"] += ms.sqrt().sum().item()
            acc[name]["n"] += share.numel()
        hooks.append(mod.register_forward_pre_hook(hook))
    for i, (x, _) in enumerate(loader):
        if i >= max_batches:
            break
        model(x.to(device))
    for h in hooks:
        h.remove()
    model.train()
    return [{"layer": name, "share": acc[name]["share"] / acc[name]["n"],
             "rms": acc[name]["rms"] / acc[name]["n"]} for name, _ in layers]


def train_one(norm, seed, tr, va, device, a):
    model = build(norm, seed, device)
    opt = torch.optim.AdamW(model.parameters(), lr=LIGHT_TRAIN["learning_rate"],
                            weight_decay=LIGHT_TRAIN["weight_decay"])
    best, best_step, bad, step, log = math.inf, 0, 0, 0, []
    best_state = None
    t0 = time.perf_counter()
    done = False
    torch.manual_seed(seed)                       # 배치 순서도 두 변형이 같게
    while not done:
        for x, y in tr:
            loss = calc_loss_batch(x, y, model, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), LIGHT_TRAIN["grad_clip"])
            opt.step()
            step += 1
            if step % a.eval_every == 0:
                v = val_loss(model, va, device)
                log.append({"step": step, "train": round(loss.item(), 5), "val": round(v, 5)})
                if v < best - 1e-4:
                    best, best_step, bad = v, step, 0
                    best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                else:
                    bad += 1
                print(f"  [{norm} s{seed}] step {step}: train {loss.item():.4f} val {v:.4f} "
                      f"(best {best:.4f} @ {best_step})", flush=True)
                if bad >= a.patience or step >= a.max_steps:
                    done = True
                    break
            if step >= a.max_steps:
                done = True
                break
    sec = time.perf_counter() - t0
    model.load_state_dict(best_state)              # 최저 지점 가중치로 측정
    stats = measure(model, va, device)
    print(f"== {norm} s{seed}: best val {best:.4f} @ {best_step} (멈춤 {step}, {sec:.0f}s)", flush=True)
    return {"norm": norm, "seed": seed, "best_val": round(best, 5), "best_step": best_step,
            "stopped_step": step, "sec": round(sec, 1),
            "params": sum(p.numel() for p in model.parameters()), "log": log, "stats": stats}


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"]
    plt.rcParams["axes.unicode_minus"] = False
    COL = {"layernorm": "#257de0", "rmsnorm": "#f47230"}
    NAME = {"layernorm": "LayerNorm (평균 빼고 크기 맞춤)", "rmsnorm": "RMSNorm (크기만 맞춤)"}

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17, 5))
    for r in results:
        steps = [p["step"] for p in r["log"]]
        ls = "-" if r["seed"] == 0 else "--"
        a.plot(steps, [p["val"] for p in r["log"]], ls, color=COL[r["norm"]], lw=2,
               label=f"{NAME[r['norm']]} s{r['seed']}: 최저 {r['best_val']:.3f}")
        a.scatter([r["best_step"]], [r["best_val"]], color=COL[r["norm"]], zorder=3)
        xs = range(len(r["stats"]))
        b.plot(xs, [s["share"] * 100 for s in r["stats"]], marker="o", ms=4, ls=ls, color=COL[r["norm"]], lw=2)
        c.plot(xs, [s["rms"] for s in r["stats"]], marker="o", ms=4, ls=ls, color=COL[r["norm"]], lw=2)
    lo = min(r["best_val"] for r in results)
    a.set_ylim(lo - 0.05, lo + 0.6)
    a.set_xlabel("step"); a.set_ylabel("val loss")
    a.set_title("① 사전 학습 val loss", fontsize=12, fontweight="bold")
    a.legend(frameon=False, fontsize=9)
    labels = [s["layer"].replace("블록", "B").replace(" 어텐션 앞", "a").replace(" FFN 앞", "f")
              for s in results[0]["stats"]]
    for ax, title, yl in ((b, "② 정규화 층 입력의 평균 성분 비율", "평균² / x²의 평균 (%)"),
                          (c, "③ 정규화 층 입력의 크기 (RMS)", "√(x²의 평균)")):
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=60, fontsize=8)
        ax.set_xlabel("모델 안의 위치 (Bna = n번 블록 어텐션 앞, Bnf = FFN 앞)")
        ax.set_ylabel(yl)
        ax.set_title(title, fontsize=12, fontweight="bold")
    for ax in (a, b, c):
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("LayerNorm vs RMSNorm", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.905, "Light 10만 자 · 차원 384 · 블록 8 · 헤드 4 · 같은 시드와 설정 · ②③은 val 최저 지점 가중치로 측정",
             ha="center", fontsize=10.5, color="#444")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=160)
    print("그림:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norms", nargs="+", default=["layernorm", "rmsnorm"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--lm-chars", type=int, default=LIGHT_DATA["chars"])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available()
                    else ("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--out", default=str(HERE / "e8_norm_compare.json"))
    a = ap.parse_args()
    device = torch.device(a.device)

    try:
        from bpe_fast import FastBPETokenizer as Tok          # encode 결과는 BPETokenizer와 같다
    except ImportError:
        from bpe import BPETokenizer as Tok
    tok = Tok(vocab_size=LIGHT_DATA["vocab_size"]).load(str(ROOT / LIGHT_DATA["vocab_path"]))
    corpus = (ROOT / "data" / "nsmc_lm_train.txt").read_text(encoding="utf-8")[:a.lm_chars]
    val_corpus = (ROOT / "data" / "nsmc_lm_val.txt").read_text(encoding="utf-8")[:a.lm_chars // 5]
    ctx = CFG["context_length"]
    tr = create_dataloader_v1(corpus, tok, batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx,
                              stride=ctx, drop_last=True, shuffle=True)
    va = create_dataloader_v1(val_corpus, tok, batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx,
                              stride=ctx, drop_last=False, shuffle=False)
    print(f"train {len(tr)} batches/epoch, val {len(va)} batches, device={device}", flush=True)

    out = Path(a.out)
    results = []
    for seed in a.seeds:
        for norm in a.norms:
            results.append(train_one(norm, seed, tr, va, device, a))
            out.write_text(json.dumps({"config": CFG, "runs": results}, ensure_ascii=False, indent=1))

    print("\n=== 요약 ===")
    for r in results:
        s = r["stats"]
        print(f"{r['norm']:9s} s{r['seed']}: best val {r['best_val']:.4f} @ {r['best_step']} | "
              f"평균 성분 비율 블록1 {s[0]['share'] * 100:.1f}% → final {s[-1]['share'] * 100:.1f}% | "
              f"RMS {s[0]['rms']:.2f} → {s[-1]['rms']:.2f}")
    print("저장:", out)
    plot(results, out.with_suffix(".png"))


if __name__ == "__main__":
    main()
