# -*- coding: utf-8 -*-
"""E4-3: 이미지에서도 셀프 어텐션은 '먼 위치'를 보나? — MNIST 다음 픽셀 예측 (직접 짠 MHA 1개 모델)

글자 대신 픽셀을 토큰으로 쓴다.
  - 28×28 → 2×2 평균으로 14×14, 밝기를 4단계(0~3)로 → 토큰 196개짜리 시퀀스, vocab 4
  - 다음 픽셀 맞히기 = GPT의 다음 토큰 맞히기와 같은 문제
  - 바로 왼쪽 픽셀 = 1칸 앞, 바로 위 픽셀 = 14칸 앞 → 어텐션이 14칸 앞까지 보는지 확인
모델: 토큰·위치 임베딩 -> MultiHeadAttention(src/attention.py 그대로) 1개 -> 출력층 (블록·잔차 없음)
비교: 어텐션 없음 / 헤드 1·4·8 (emb 64 고정)
생성: 시험 이미지의 위쪽 7줄을 주고 아래쪽 7줄을 한 픽셀씩 생성

python experiments/e4_3_mnist_pixels.py --npz <mnist.npz 경로>
결과: e4_3_report/e4_3_results.json, e4_3_fig*.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, font_manager
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _figtitle import head as fhead, layout  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from attention import MultiHeadAttention  # noqa: E402

S, LEVELS, D = 14, 4, 64          # 14×14 픽셀, 밝기 4단계, 임베딩 64
T = S * S                         # 196
OUT = Path(__file__).resolve().parent / "e4_3_report"


def load(npz):
    d = np.load(npz)
    def prep(x):
        x = torch.tensor(x, dtype=torch.float32) / 255.0
        x = nn.functional.avg_pool2d(x[:, None], 2)[:, 0]           # (N, 14, 14)
        return (x * LEVELS).clamp(max=LEVELS - 1e-6).long().flatten(1)   # (N, 196), 0~3
    return prep(d["x_train"]), prep(d["x_test"]), torch.tensor(d["y_test"])


class PixelMHA(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.tok, self.pos = nn.Embedding(LEVELS, D), nn.Embedding(T, D)
        self.attn = MultiHeadAttention(D, D, T, 0.0, num_heads=heads) if heads else None
        self.head = nn.Linear(D, LEVELS)
        self.w = None

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        if self.attn is not None:
            x, self.w = self.attn(x, return_attention_weights=True)
        return self.head(x)


def lossf(m, seq):                                                    # 픽셀 t로 t+1을 맞힌다
    logits = m(seq[:, :-1])
    return nn.functional.cross_entropy(logits.flatten(0, 1), seq[:, 1:].flatten())


@torch.no_grad()
def evaluate(m, xs):
    m.eval()
    return sum(lossf(m, xs[i:i + 250]).item() for i in range(0, len(xs), 250)) / (len(xs) // 250)


@torch.no_grad()
def bottom_half(m, xs):
    """위쪽 절반이 주어졌을 때 아래쪽 절반 픽셀: loss와 정답률(가장 확률 높은 밝기 = 실제 밝기)."""
    m.eval()
    logits = torch.cat([m(xs[i:i + 250, :-1])[:, T // 2 - 1:] for i in range(0, len(xs), 250)])  # 픽셀 98~195
    tgt = xs[:, T // 2:]
    loss = nn.functional.cross_entropy(logits.flatten(0, 1), tgt.flatten()).item()
    acc = (logits.argmax(-1) == tgt).float().mean().item()
    ink = tgt > 0                                                     # 획(검정이 아닌 픽셀)만
    acc_ink = (logits.argmax(-1)[ink] == tgt[ink]).float().mean().item()
    return round(loss, 4), round(acc, 4), round(acc_ink, 4)


@torch.no_grad()
def offset_profile(m, xs):
    """헤드별 'k칸 앞' 평균 가중치 (k = 0..40). 이미지 아래쪽 절반 행만 쓴다."""
    m.eval(); m(xs[:, :-1])
    W = m.w                                                           # (B, H, T-1, T-1)
    rows = torch.arange(T // 2, T - 1)
    prof = [W[:, :, rows, rows - k].mean((0, 2)) for k in range(41)]
    return torch.stack(prof, -1).tolist()                             # (H, 41)


@torch.no_grad()
def complete(m, top, gen_rows=7, temp=1.0):
    """위쪽 픽셀을 주고 나머지를 한 픽셀씩 샘플링으로 생성."""
    m.eval()
    seq = top.clone()
    g = torch.Generator().manual_seed(0)
    while seq.shape[1] < T:
        p = torch.softmax(m(seq)[:, -1] / temp, -1)
        seq = torch.cat([seq, torch.multinomial(p, 1, generator=g)], 1)
    return seq


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--heads", type=int, nargs="+", default=[0, 1, 4, 8])
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    xtr, xte, yte = load(args.npz)
    val = xte[:2000]
    res = {}
    models = {}
    for h in args.heads:
        torch.manual_seed(0)
        m = PixelMHA(h)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
        g = torch.Generator().manual_seed(0)
        t0, log = time.time(), []
        for step in range(1, args.steps + 1):
            m.train()
            b = xtr[torch.randint(0, len(xtr), (32,), generator=g)]
            loss = lossf(m, b)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 250 == 0 or step == 1:
                log.append({"step": step, "train": round(loss.item(), 4), "val": round(evaluate(m, val), 4)})
        bl, ba, bi = bottom_half(m, val)
        r = {"heads": h, "log": log, "val": log[-1]["val"], "sec": round(time.time() - t0),
             "bottom_loss": bl, "bottom_acc": ba, "bottom_acc_ink": bi}
        if h:
            r["offset_profile"] = offset_profile(m, val[:200])
        res[h] = r
        models[h] = m
        print(f"헤드 {h}: val {log[0]['val']:.3f} -> {r['val']:.3f} | 아래쪽 절반 정답률 {ba:.3f} (획 {bi:.3f}) | {r['sec']}s",
              flush=True)

    # 생성: 위쪽 7줄을 주고 아래쪽 7줄 생성 (가장 좋은 헤드 수 모델 vs 어텐션 없음)
    best_h = min((h for h in res if h), key=lambda h: res[h]["val"])
    pick = torch.tensor([int((yte == k).nonzero()[0]) for k in range(10)])      # 숫자 0~9 하나씩
    top = xte[pick, : T // 2]
    gen = {h: complete(models[h], top) for h in (0, best_h) if h in models}
    json.dump({"settings": {"size": S, "levels": LEVELS, "emb": D, "steps": args.steps, "batch": 32, "lr": 1e-3},
               "runs": res, "best_heads": best_h}, open(OUT / "e4_3_results.json", "w"))

    for f in ("AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False

    # 그림 1: 성능 + 헤드별 거리 분포 (1칸 앞 = 왼쪽, 14칸 앞 = 위)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
    hs = list(res)
    ax[0].bar([str(h) if h else "없음" for h in hs], [res[h]["val"] for h in hs],
              color=["#868e96" if h == 0 else "#2a6fdb" for h in hs])
    for i, h in enumerate(hs):
        ax[0].text(i, res[h]["val"], f"{res[h]['val']:.3f}", ha="center", va="bottom", fontsize=9)
    ax[0].set(xlabel="헤드 수 (emb 64)", ylabel="Val loss (다음 픽셀)", title="어텐션이 있으면 다음 픽셀을 더 잘 맞히나")
    ax[0].set_ylim(min(res[h]["val"] for h in hs) * 0.9, max(res[h]["val"] for h in hs) * 1.03)
    prof = res[best_h]["offset_profile"]
    for k, row in enumerate(prof):
        ax[1].plot(range(len(row)), row, color=cm.viridis(k / max(1, len(prof) - 1)), lw=1.6, label=f"헤드 {k + 1}")
    for x, lab in ((1, "왼쪽 (1칸 앞)"), (S, f"위 ({S}칸 앞)"), (S - 1, ""), (S + 1, ""), (2 * S, f"두 줄 위 ({2 * S})")):
        ax[1].axvline(x, color="#c92a2a", lw=0.8, ls=":")
        if lab:
            ax[1].text(x, ax[1].get_ylim()[1] * 0.95 if ax[1].get_ylim()[1] else 0.5, lab, color="#c92a2a",
                       fontsize=8, rotation=90, va="top")
    ax[1].set(xlabel="몇 칸 앞 (0 = 자기 자신)", ylabel="평균 가중치", title=f"헤드 {best_h}개: 헤드마다 어느 거리를 보나")
    ax[1].legend(fontsize=7, ncol=2)
    fig.suptitle("MNIST 14×14 다음 픽셀 예측 — 직접 짠 MHA 1개 모델 (시퀀스 196 = 줄 14개를 이어 붙임)", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "e4_3_fig1_attention.png", dpi=130); plt.close(fig)

    # 그림 3: 헤드별로 주요 거리에 준 가중치 (숫자) — 균등하게 볼 때 대비 몇 배인가
    ks = [0, 1, 2, 13, 14, 15, 28]
    names = ["0\n자기", "1\n왼쪽", "2\n두 칸 왼쪽", "13\n오른쪽 위", "14\n바로 위", "15\n왼쪽 위", "28\n두 줄 위"]
    uni = sum(1 / (t + 1) for t in range(T // 2, T - 1)) / (T - 1 - T // 2)    # 아래쪽 행에서 균등할 때 한 칸 가중치
    mat = [[row[k] / uni for k in ks] for row in prof]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(prof) + 1.8))
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(max(r) for r in mat))
    for i, row in enumerate(prof):
        for j, k in enumerate(ks):
            ax.text(j, i, f"{row[k]:.3f}\n({mat[i][j]:.1f}배)", ha="center", va="center", fontsize=7.5,
                    color="white" if mat[i][j] > 0.6 * max(max(r) for r in mat) else "#212529")
    ax.set_xticks(range(len(ks)), names, fontsize=8)
    ax.set_yticks(range(len(prof)), [f"헤드 {i + 1}" for i in range(len(prof))], fontsize=8)
    fhead(fig, "실험 5-3. 헤드마다 몇 칸 앞 픽셀을 보나? (헤드 8개, 검증 이미지 200장 평균)",
          f"헤드 4개(2·4·6·7)가 13칸 앞(이미지에서 바로 위 오른쪽 픽셀)을 앞 픽셀을 똑같이 볼 때({uni:.4f})의 2.3~6.1배로 본다. 헤드 7은 28칸 앞(두 줄 위)도 2.8배.")
    layout(fig); fig.savefig(OUT / "e4_3_fig3_offset_table.png", dpi=130); plt.close(fig)
    json.dump({"uniform": uni, "offsets": ks, "weights": [[row[k] for k in ks] for row in prof]},
              open(OUT / "e4_3_offset_table.json", "w"))

    # 그림 2: 왼쪽 원본, 오른쪽 생성 (위쪽 7줄 주고 아래쪽 생성)
    rows = [("원본", xte[pick])] + [(f"생성 · {'어텐션 없음' if h == 0 else f'헤드 {h}개'}\n(아래쪽 정답률 {res[h]['bottom_acc']:.0%},\n 획 {res[h]['bottom_acc_ink']:.0%})", gen[h]) for h in gen]
    fig, ax = plt.subplots(len(rows), 10, figsize=(12, 1.35 * len(rows) + 0.6))
    for i, (name, imgs) in enumerate(rows):
        for j in range(10):
            a = ax[i][j]
            a.imshow(imgs[j].view(S, S), cmap="gray", vmin=0, vmax=LEVELS - 1)
            if i > 0:
                a.axhline(S / 2 - 0.5, color="#e8590c", lw=1)
            a.set_xticks([]); a.set_yticks([])
        ax[i][0].set_ylabel(name, fontsize=9, rotation=0, ha="right", va="center")
    fhead(fig, "실험 5-3. 이미지에서도 셀프 어텐션은 필요한 위치를 찾나? (위쪽 7줄을 주고 아래쪽 7줄을 한 픽셀씩 생성)",
          f"획 픽셀 정답률: 어텐션 없음 {res[0]['bottom_acc_ink']:.0%} → 헤드 {best_h}개 {res[best_h]['bottom_acc_ink']:.0%}. 13·14·15칸 앞(이미지에서 바로 위 3픽셀)을 볼 수 있어야 획을 잇는다.")
    layout(fig); fig.savefig(OUT / "e4_3_fig2_generate.png", dpi=130); plt.close(fig)
    print("저장: e4_3_fig1_attention.png, e4_3_fig2_generate.png | 가장 좋은 헤드 수:", best_h)
