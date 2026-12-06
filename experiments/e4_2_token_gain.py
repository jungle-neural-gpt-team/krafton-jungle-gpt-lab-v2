# -*- coding: utf-8 -*-
"""E4-2 보조: 리뷰 데이터의 어떤 토큰에서 어텐션이 도움이 되나 (Light, 직접 짠 MHA 1개 모델)

같은 조건으로 '어텐션 없음'과 '헤드 16개'를 학습한 뒤, 검증 토큰마다
    도움 = (어텐션 없음의 그 토큰 loss) − (헤드 16개의 그 토큰 loss)
를 계산해 토큰 종류별·위치별로 묶는다.

python experiments/e4_2_token_gain.py  ->  e4_2_report/e4_2_token_gain.json, e4_2_fig9_token_gain.png
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e4_2_heads as E  # noqa: E402

STEPS, SEED, HEADS = 1500, 0, 16


def train(heads, data):
    train_dl = data[0]
    torch.manual_seed(SEED)
    m = E.MHAOnly(128, heads)
    opt = torch.optim.AdamW(m.parameters(), lr=E.LIGHT_TRAIN["learning_rate"],
                            weight_decay=E.LIGHT_TRAIN["weight_decay"])
    step = 0
    while step < STEPS:
        for x, y in train_dl:
            m.train()
            loss = E.loss_of(m, x, y)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), E.LIGHT_TRAIN["grad_clip"]); opt.step()
            step += 1
            if step >= STEPS:
                break
    return m.eval()


@torch.no_grad()
def token_losses(m, batches):
    out = []
    for x, y in batches:
        out.append(nn.functional.cross_entropy(m(x).transpose(1, 2), y, reduction="none"))
    return torch.cat(out)                                   # (N, T)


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


if __name__ == "__main__":
    data, _ = E.load_data(25)
    tok = E.BPETokenizer().load(E.ROOT / E.LIGHT_DATA["vocab_path"])
    val = data[1]
    m0, mh = train(0, data), train(HEADS, data)
    l0, lh = token_losses(m0, val), token_losses(mh, val)
    gain = l0 - lh                                          # + 이면 어텐션이 도움
    X = torch.cat([x for x, _ in val]); Y = torch.cat([y for _, y in val])
    print(f"평균 loss: 어텐션 없음 {l0.mean():.3f} / 헤드 {HEADS}개 {lh.mean():.3f} / 도움 평균 {gain.mean():.3f}")

    by_kind = defaultdict(list)
    for t_id, g in zip(Y.flatten().tolist(), gain.flatten().tolist()):
        by_kind[kind(tok.decode([t_id]))].append(g)
    kinds = sorted(by_kind, key=lambda k: -sum(by_kind[k]) / len(by_kind[k]))
    summary = {k: {"n": len(v), "gain": round(sum(v) / len(v), 4)} for k, v in by_kind.items()}
    for k in kinds:
        print(f"  {k:12s} n={summary[k]['n']:5d}  도움 평균 {summary[k]['gain']:+.3f}")

    T = gain.shape[1]
    pos_gain = gain.mean(0).tolist()                        # 창 안의 위치별 (앞 문맥이 몇 개 있나)

    # 도움이 가장 컸던 / 가장 손해였던 예 (앞 문맥 8토큰 + 정답)
    flat = gain.flatten()
    def ex(idx):
        n, t = divmod(idx, T)
        ctx = tok.decode(X[n, max(0, t - 8): t + 1].tolist()).replace("\n", " ")
        return {"앞 문맥": ctx, "정답": tok.decode([Y[n, t].item()]), "위치": t,
                "도움": round(flat[idx].item(), 2)}
    best = [ex(i) for i in flat.argsort(descending=True)[:12].tolist()]
    worst = [ex(i) for i in flat.argsort()[:6].tolist()]
    for e in best[:8]:
        print("  +", e)

    out = {"heads": HEADS, "steps": STEPS, "seed": SEED, "mean_loss_noatt": round(l0.mean().item(), 4),
           "mean_loss_heads": round(lh.mean().item(), 4), "by_kind": summary, "pos_gain": pos_gain,
           "best": best, "worst": worst}
    (E.OUT / "e4_2_token_gain.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    for f in ("AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    vals = [summary[k]["gain"] for k in kinds]
    ax[0].barh(range(len(kinds)), vals, color=["#2a6fdb" if v > 0 else "#c92a2a" for v in vals])
    ax[0].set_yticks(range(len(kinds)), [f"{k} (n={summary[k]['n']:,})" for k in kinds])
    ax[0].invert_yaxis(); ax[0].axvline(0, color="#212529", lw=0.8)
    for i, v in enumerate(vals):
        ax[0].text(v, i, f" {v:+.2f}", va="center", fontsize=9)
    ax[0].set(xlabel="도움 = 어텐션 없음 loss − 헤드 16개 loss (클수록 어텐션이 도움)", title="토큰 종류별: 어디서 어텐션이 도움이 되나")
    w = 8
    smooth = [sum(pos_gain[max(0, i - w): i + 1]) / len(pos_gain[max(0, i - w): i + 1]) for i in range(T)]
    ax[1].plot(range(T), pos_gain, color="#adb5bd", lw=1, label="위치별")
    ax[1].plot(range(T), smooth, color="#2a6fdb", lw=2, label="이동 평균 (9칸)")
    ax[1].axhline(0, color="#212529", lw=0.8)
    ax[1].set(xlabel="창 안의 위치 (= 볼 수 있는 앞 토큰 수)", ylabel="도움 평균", title="앞 문맥이 많을수록 도움이 커지나")
    ax[1].legend(fontsize=8)
    fig.suptitle(f"리뷰 데이터(Light)에서 어텐션의 쓸모 — 어텐션 없음 vs 헤드 {HEADS}개, 같은 조건·시드 0", fontsize=11)
    fig.tight_layout(); fig.savefig(E.OUT / "e4_2_fig9_token_gain.png", dpi=130)
    print("저장: e4_2_fig9_token_gain.png")
