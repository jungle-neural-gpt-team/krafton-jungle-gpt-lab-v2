# -*- coding: utf-8 -*-
"""E4-3 보조: 픽셀 하나를 만들 때 어텐션이 '어디를 봤는지' 이미지 위에 그리기

헤드 8개 모델(e4_3_mnist_pixels.py와 같은 조건)로, 아래쪽 획 픽셀 하나를 예측하는 순간의
가중치(앞 픽셀 전체에 대한 비율)를 14×14 위에 다시 펼쳐 그린다.
  위: 숫자 0~9 각각, 8개 헤드 가중치 평균
  아래: 숫자 하나에서 헤드별
python experiments/e4_3_mnist_where.py --npz <mnist.npz 경로>  ->  e4_3_report/e4_3_fig4_where.png
"""
import argparse
import sys
from pathlib import Path

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from _figtitle import head as fhead, layout

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e4_3_mnist_pixels as P  # noqa: E402

S, T = P.S, P.T

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    args = ap.parse_args()
    xtr, xte, yte = P.load(args.npz)
    torch.manual_seed(0)
    m = P.PixelMHA(8)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
    g = torch.Generator().manual_seed(0)
    for step in range(args.steps):
        m.train()
        loss = P.lossf(m, xtr[torch.randint(0, len(xtr), (32,), generator=g)])
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()

    pick = [int((yte == k).nonzero()[0]) for k in range(10)]
    imgs = xte[pick]
    queries, maps = [], []
    with torch.no_grad():
        m(imgs[:, :-1])
        W = m.w                                                     # (10, 8, 195, 195)
    for i in range(10):
        img = imgs[i]
        # 아래쪽 절반에서, 바로 위 픽셀도 획인 첫 획 픽셀 (위를 볼 이유가 있는 픽셀)
        q = next((t for t in range(T // 2 + S, T) if img[t] > 0 and img[t - S] > 0),
                 next(t for t in range(T // 2, T) if img[t] > 0))
        w = W[i, :, q - 1, :q]                                      # 픽셀 q를 예측할 때의 가중치 (8, q)
        full = torch.zeros(8, T); full[:, :q] = w
        queries.append(q); maps.append(full.view(8, S, S))

    for f in ("AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(3, 10, figsize=(14, 4.9), gridspec_kw={"height_ratios": [1, 1, 1]})
    def mark(a, q):
        r, c = divmod(q, S)
        a.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="#e8590c", lw=2))
    for i in range(10):
        q = queries[i]
        known = imgs[i].clone().float(); known[q:] = -1                    # 아직 안 만든 픽셀은 회색
        ax[0][i].imshow(known.view(S, S), cmap="gray", vmin=-1, vmax=P.LEVELS - 1)
        mark(ax[0][i], q)
        avg = maps[i].mean(0)
        ax[1][i].imshow(avg, cmap="Reds", vmin=0, vmax=avg.max())
        mark(ax[1][i], q)
        r, c = divmod(q, S)
        up = avg[r - 1, max(0, c - 1): c + 2].sum().item()                # 바로 윗줄 3칸에 준 비율
        ax[1][i].set_xlabel(f"윗줄 3칸 {up:.0%}", fontsize=8)
        for a in (ax[0][i], ax[1][i]):
            a.set_xticks([]); a.set_yticks([])
    k = 7 if len(maps) > 7 else 0                                           # 숫자 7에서 헤드별
    for h in range(8):
        a = ax[2][h]
        a.imshow(maps[k][h], cmap="Reds", vmin=0, vmax=maps[k][h].max())
        mark(a, queries[k]); a.set_xticks([]); a.set_yticks([])
        a.set_xlabel(f"헤드 {h + 1}", fontsize=8)
    for a in ax[2][8:]:
        a.axis("off")
    ax[0][0].set_ylabel("지금까지 만든\n픽셀", fontsize=8)
    ax[1][0].set_ylabel("헤드 8개 평균\n가중치", fontsize=8)
    ax[2][0].set_ylabel(f"숫자 {k}를 만들 때\n헤드별로 본 곳", fontsize=8)
    ups = []
    for i in range(10):
        r, c = divmod(queries[i], S)
        ups.append(maps[i].mean(0)[r - 1, max(0, c - 1): c + 2].sum().item())
    uni3 = 3 / (sum(queries) / 10)
    fhead(fig, "실험 5-3. 픽셀 하나를 만들 때 셀프 어텐션은 어디를 봤나? (주황 칸 = 만들 픽셀, 빨갈수록 많이 봄)",
          f"13·14·15칸 앞(이미지에서 바로 위 3픽셀)에 평균 {sum(ups) / 10:.0%}(숫자별 {min(ups):.0%}~{max(ups):.0%}). 앞 픽셀을 똑같이 볼 때({uni3:.1%})의 약 {sum(ups) / 10 / uni3:.0f}배.")
    layout(fig); fig.savefig(P.OUT / "e4_3_fig4_where.png", dpi=130)
    ups = []
    for i in range(10):
        r, c = divmod(queries[i], S)
        ups.append(maps[i].mean(0)[r - 1, max(0, c - 1): c + 2].sum().item())
    print("윗줄 3칸에 준 비율(숫자 0~9):", [round(u, 2) for u in ups], "평균", round(sum(ups) / 10, 3),
          "| 균등이면 3칸 =", round(3 / (sum(queries) / 10), 3))
