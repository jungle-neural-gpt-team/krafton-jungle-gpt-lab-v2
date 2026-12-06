# -*- coding: utf-8 -*-
"""Day 6: rebuild Day 5 experiment 5-2 (where attention helps) with mha_res.

Trains residual+pre-LN no-attention and head-16 models on the same Light data,
then measures per-token gain = (no attention loss) - (head 16 loss), grouped by
token kind and by position.  The Day 5 mha numbers are loaded from the Day 5 JSON
as a reference; the Day 5 files are not modified.

    python experiments/e6_report/e6_token_gain.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
import e4_2_heads as E  # noqa: E402
from e6_day5_rebuild import OUT, STEPS, configure_plot  # noqa: E402
from e6_residual_runner import ResidualMHA  # noqa: E402

SEED = 0
HEADS = 16
DAY5_TG = ROOT / "experiments/e4_2_report/e4_2_token_gain.json"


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


def train(heads, data, use_norm=True, use_shortcut=True, seed=None):
    train_dl = data[0]
    if seed is not None:
        global SEED
        SEED = seed
    torch.manual_seed(SEED)
    model = ResidualMHA(128, heads, use_norm=use_norm, use_shortcut=use_shortcut)
    opt = torch.optim.AdamW(model.parameters(), lr=E.LIGHT_TRAIN["learning_rate"],
                            weight_decay=E.LIGHT_TRAIN["weight_decay"])
    step = 0
    while step < STEPS:
        for x, y in train_dl:
            model.train()
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), E.LIGHT_TRAIN["grad_clip"])
            opt.step()
            step += 1
            if step >= STEPS:
                break
    return model.eval()


@torch.no_grad()
def token_losses(model, batches):
    out = []
    for x, y in batches:
        out.append(F.cross_entropy(model(x).transpose(1, 2), y, reduction="none"))
    return torch.cat(out)


def write_report(out, summary, pos):
    d5 = out.get("day5_mha", {})
    kinds = sorted(summary, key=lambda k: -summary[k]["gain"])
    first = next((i for i, v in enumerate(pos) if v > 0), None)
    lines = ["# Day 6 실험 5-2 — 어텐션이 어디서 도움이 되나 (mha_res)", "",
             "> **조건:** Light, 1,500스텝, 시드 0, 어텐션 없음 vs 헤드 16개. 도움 = (어텐션 없음의 토큰 loss) − (헤드 16개 토큰 loss). 양수면 어텐션이 도움. `mha_res`는 잔차+사전 LayerNorm 모델이고, Day 5 `mha`는 같은 분석을 MHA-only로 한 기존 결과다.", "",
             "## 토큰 종류별", "",
             "| 토큰 종류 | 개수 | mha_res 도움 | Day 5 mha 도움 (참고) |",
             "|---|---:|---:|---:|"]
    for k in kinds:
        old = d5.get("by_kind", {}).get(k, {}).get("gain")
        old_s = "—" if old is None else f"{old:+.3f}"
        lines.append(f"| {k} | {summary[k]['n']:,} | {summary[k]['gain']:+.3f} | {old_s} |")
    lines += ["", "## 위치별", "",
             f"- 양수로 처음 바뀌는 위치: {first if first is not None else '없음'}",
             "- 위치 10/20/40/80/127: " + ", ".join(
                 f"{i}: {pos[i]:+.3f}" for i in (10, 20, 40, 80, 127) if i < len(pos)),
             f"- 마지막 40칸 평균: {sum(pos[-40:]) / len(pos[-40:]):+.3f}",
             ]
    if d5:
        dp = d5["pos_gain"]
        lines.append(f"- Day 5 mha: 첫 양수 {next((i for i, v in enumerate(dp) if v > 0), None)}, "
                     f"마지막 40칸 평균 {sum(dp[-40:]) / len(dp[-40:]):+.3f}")
    lines += ["", "## 읽는 법", "",
              "- 토큰 종류는 BPE 조각 기준이라 '단어' 단위가 아니다. 공백이 단어 경계, 앞에 공백이 붙은 조각이 단어 첫 조각, 나머지가 단어 안 조각이다.",
              "- 앞 문맥이 거의 없을 때는 어텐션이 손해이고, 앞 토큰이 쌓이면 도움이 커지는지 본다.",
              "- Day 5 mha와 방향이 같으면 잔차+LN을 넣어도 어텐션이 쓰는 자리와 정도에는 큰 변화가 없다는 뜻이다.",
              "", "## 한계", "",
              "- 시드 1개, 검증 분할 1개다. 토큰 종류별 개수는 많지만 위치별 값은 서로 독립이 아니다.",
              "- Day 5 mha는 LN/잔차가 없는 모델이라 구조 차이가 도움 값에 섞여 있다.", ""]
    (OUT / "e6_exp5_2_token_gain.md").write_text("\n".join(lines), encoding="utf-8")
    print("보고서 저장:", OUT / "e6_exp5_2_token_gain.md")


def main():
    E.set_scale("light")
    data, _ = E.load_data(25)
    val = data[1]
    tok = E.BPETokenizer().load(ROOT / E.LIGHT_DATA["vocab_path"])
    m0, mh = train(0, data), train(HEADS, data)
    l0, lh = token_losses(m0, val), token_losses(mh, val)
    gain = l0 - lh
    X = torch.cat([x for x, _ in val])
    Y = torch.cat([y for _, y in val])
    print(f"평균 loss: 없음 {l0.mean():.4f} / h16 {lh.mean():.4f} / 도움 {gain.mean():+.4f}")

    labels = [tok.decode([i]) for i in Y.flatten().tolist()]
    by_kind = defaultdict(list)
    for t, g in zip(labels, gain.flatten().tolist()):
        by_kind[kind(t)].append(g)
    summary = {k: {"n": len(v), "gain": round(sum(v) / len(v), 4)} for k, v in by_kind.items()}
    for k in sorted(summary, key=lambda k: -summary[k]["gain"]):
        print(f"  {k:16s} n={summary[k]['n']:5d} 도움 {summary[k]['gain']:+.3f}")

    T = gain.shape[1]
    pos_gain = gain.mean(0).tolist()
    flat = gain.flatten()

    def example(idx):
        n, t = divmod(idx, T)
        ctx = tok.decode(X[n, max(0, t - 8): t + 1].tolist()).replace("\n", " ")
        return {"앞 문맥": ctx, "정답": tok.decode([Y[n, t].item()]), "위치": t,
                "도움": round(flat[idx].item(), 2)}

    best = [example(i) for i in flat.argsort(descending=True)[:12].tolist()]
    worst = [example(i) for i in flat.argsort()[:6].tolist()]
    for e in best[:6]:
        print("  +", e)

    out = {"heads": HEADS, "steps": STEPS, "seed": SEED,
           "mean_loss_noatt": round(l0.mean().item(), 4),
           "mean_loss_heads": round(lh.mean().item(), 4),
           "mean_gain": round(gain.mean().item(), 4),
           "by_kind": summary, "pos_gain": pos_gain,
           "best": best, "worst": worst}
    day5 = json.loads(DAY5_TG.read_text(encoding="utf-8")) if DAY5_TG.exists() else None
    if day5:
        out["day5_mha"] = {"by_kind": day5["by_kind"], "pos_gain": day5["pos_gain"],
                           "mean_loss_noatt": day5["mean_loss_noatt"],
                           "mean_loss_heads": day5["mean_loss_heads"]}
    (OUT / "e6_exp5_2_token_gain.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(out, summary, pos_gain)

    plt = configure_plot()
    import matplotlib.pyplot as plt
    from _figtitle import head, layout

    kinds = sorted(summary, key=lambda k: -summary[k]["gain"])
    d5 = out["day5_mha"]["by_kind"] if out.get("day5_mha") else {}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    y = range(len(kinds))
    mh = [summary[k]["gain"] for k in kinds]
    d5v = [d5.get(k, {}).get("gain", 0.0) for k in kinds]
    ax[0].barh([i - 0.18 for i in y], mh, height=0.34, color="#2a6fdb", label="mha_res (Day 6)")
    ax[0].barh([i + 0.18 for i in y], d5v, height=0.34, color="#adb5bd", label="Day 5 mha (참고)")
    ax[0].set_yticks(list(y), [f"{k} (n={summary[k]['n']:,})" for k in kinds])
    ax[0].invert_yaxis(); ax[0].axvline(0, color="#212529", lw=0.8)
    for i, v in enumerate(mh):
        ax[0].text(v, i - 0.18, f" {v:+.2f}", va="center", fontsize=8)
    for i, v in enumerate(d5v):
        ax[0].text(v, i + 0.18, f" {v:+.2f}", va="center", fontsize=8, color="#495057")
    ax[0].set(xlabel="도움 = 어텐션 없음 loss - 헤드 16개 loss", title="토큰 종류별")
    ax[0].legend(fontsize=8, loc="lower right")

    def smooth(v, w=8):
        return [sum(v[max(0, i - w): i + 1]) / len(v[max(0, i - w): i + 1]) for i in range(len(v))]

    pos = out["pos_gain"]
    ax[1].plot(range(T), pos, color="#a5d8ff", lw=1, label="mha_res 위치별")
    ax[1].plot(range(T), smooth(pos), color="#1c7ed6", lw=2.2, label="mha_res 이동 평균 (9칸)")
    if d5:
        dp = out["day5_mha"]["pos_gain"]
        ax[1].plot(range(T), dp, color="#868e96", lw=1, ls="--", label="Day 5 mha 위치별")
        ax[1].plot(range(T), smooth(dp), color="#495057", lw=1.8, ls="--", label="Day 5 mha 이동 평균")
    ax[1].axhline(0, color="#212529", lw=0.8)
    ax[1].set(xlabel="창 안의 위치 (= 볼 수 있는 앞 토큰 수)", ylabel="도움 평균",
              title="앞 문맥이 많을수록 도움이 커지나")
    ax[1].legend(fontsize=7, loc="upper left")

    g = summary
    def gv(k):
        return g.get(k, {}).get("gain", 0.0)
    first_pos = next((i for i, v in enumerate(pos) if v > 0), None)
    answer = (f"mha_res 도움 평균은 공백 {gv('공백'):+.2f}, 단어 첫 조각 {gv('단어 첫 조각'):+.2f}, "
              f"단어 안 조각 {gv('단어 안 조각'):+.2f}.")
    if first_pos is not None:
        answer += f" 양수로 처음 바뀌는 위치는 {first_pos}번째."
    if out.get("day5_mha"):
        answer += f" Day 5 mha와 같은 방향(공백 {d5.get('공백', {}).get('gain', 0.0):+.2f})."
    head(fig, "실험 5-2. 잔차+LN에서도 어텐션은 같은 토큰에서 도움이 되나? (Light, 어텐션 없음 vs 헤드 16개, 시드 0)",
         answer, top=0.82)
    layout(fig)
    path = OUT / "e6_fig5_2_token_gain.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("저장:", OUT / "e6_exp5_2_token_gain.json", path)


if __name__ == "__main__":
    main()