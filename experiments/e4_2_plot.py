# -*- coding: utf-8 -*-
"""E4-2 그림 (직접 짠 MHA 1개 모델, 리뷰 데이터 Light)

    python experiments/e4_2_plot.py

e4_2_report/의 e4_2_results*.json 중 arch == "mha", data == "light"인 실행만 쓴다.
  fig1 ① 임베딩 차원을 높이면 무조건 좋아질까?
  fig2 ② 헤드는 몇 개로 나눌까? (어텐션 없음 기준선 포함)
  fig3 ③ 학습하면서 단어별 비율이 어떻게 바뀌나 (헤드 4개, 시드 0)
  fig4 ④ 헤드별 분포를 겹쳐 그리기 (문장 하나 / 검증 데이터 전체)
  fig5 ④ 잘 나뉘었나: 헤드끼리 겹침 + 헤드 하나씩 끄기
  fig6 ⑤ K·V 공유: 캐시를 줄이면 성능은?
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, font_manager
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _figtitle import head, layout  # noqa: E402

OUT = Path(__file__).resolve().parent / "e4_2_report"
ALL, TOK = {}, []
for f in sorted(OUT.glob("e4_2_results*.json")):
    R = json.loads(f.read_text())
    ALL.update({f"{f.name}:{k}": v for k, v in R["runs"].items()})
    if R.get("sentence_tokens") and "잔잔" in "".join(R["sentence_tokens"]):
        TOK = R["sentence_tokens"]
MHA = [r for r in ALL.values() if r.get("arch") == "mha" and r.get("data", "light") == "light"]
RUNS = [r for r in MHA if r.get("scale", "light") == "light"]
LABELS = [t.replace("\n", " ").strip() or "␣" for t in TOK]

for f in ("AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
C = ["#2a6fdb", "#e8590c", "#2f9e44", "#9c36b5", "#c92a2a", "#868e96"]
INK, MUTED = "#212529", "#868e96"
saved = []


def pick(d=None, h=None, kv=None, seed=None):
    return [r for r in RUNS if (d is None or r["d"] == d) and (h is None or r["heads"] == h)
            and (kv is None or r["kv_heads"] == kv) and (seed is None or r["seed"] == seed)]


def stat(v):
    return sum(v) / len(v), min(v), max(v)


def band(ax, xs, groups, fn, color, label, marker="o"):
    m, lo, hi = zip(*[stat([fn(r) for r in g]) for g in groups])
    ax.plot(xs, m, color=color, lw=2, marker=marker, ms=6, label=label)
    ax.fill_between(xs, lo, hi, color=color, alpha=0.15, lw=0)
    return m


VAL = lambda r: r["log"][-1]["val"]
TRAIN = lambda r: r["log"][-1]["train"]
MS = lambda r: r["sec_per_step"] * 1000
NOATT = pick(d=128, h=0)


def baseline(ax, fn=VAL, label="어텐션 없음 (기준)"):
    if NOATT:
        m, lo, hi = stat([fn(r) for r in NOATT])
        ax.axhspan(lo, hi, color=MUTED, alpha=0.2, lw=0)
        ax.axhline(m, color=MUTED, lw=1.5, ls="--", label=label)


def save(fig, name):
    layout(fig)
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    saved.append(name)


# ---------------------------------------------------------------- ① 크기
ds = sorted({r["d"] for r in pick(h=4, kv=4)})
if len(ds) >= 3:
    g = [pick(d=d, h=4, kv=4) for d in ds]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    band(ax[0], ds, g, VAL, C[0], "Val loss (마지막)")
    band(ax[0], ds, g, lambda r: min(e["val"] for e in r["log"]), C[1], "Val loss (학습 중 최저)", marker="s")
    band(ax[0], ds, g, TRAIN, MUTED, "Train loss (마지막)", marker="^")
    ax[0].set(xlabel="emb_dim (헤드 4개 고정)", ylabel="loss (마지막)", title="① 크기를 키우면 loss는?")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(ds, [str(d) for d in ds])
    ax[0].legend(fontsize=8)
    gap = [stat([VAL(r) - TRAIN(r) for r in x])[0] for x in g]
    ax[1].bar([str(d) for d in ds], gap, color=C[0], width=0.6)
    for i, v in enumerate(gap):
        ax[1].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax[1].set(xlabel="emb_dim", ylabel="Val − Train", title="외우기 정도 (클수록 과적합)")
    band(ax[2], ds, g, MS, C[2], "학습 시간")
    for d, x in zip(ds, g):
        ax[2].annotate(f"{x[0]['params'] / 1000:.0f}K", (d, stat([MS(r) for r in x])[0]),
                       textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax[2].set(xlabel="emb_dim (숫자 = 파라미터 수)", ylabel="ms / step", title="비용: 스텝당 학습 시간")
    ax[2].set_xscale("log", base=2)
    ax[2].set_xticks(ds, [str(d) for d in ds])
    head(fig, "실험 1. 임베딩 차원을 늘리면 성능(Val loss)이 무조건 좋아질까?", "아니다. Val loss는 emb 256(5.26)이 최저이고 768은 6.13. 클수록 외우기(Val − Train)가 0.49 → 3.36으로 커진다. (헤드 4개, Light, 시드 3개)")
    save(fig, "e4_2_fig1_size.png")

# ---------------------------------------------------------------- ② 헤드 수
hs = sorted({r["heads"] for r in pick(d=128) if r["heads"] > 0 and r["kv_heads"] == r["heads"]})
if len(hs) >= 3:
    g = [pick(d=128, h=h, kv=h) for h in hs]
    xs, xl = list(range(len(hs))), [f"{h}\n(D {128 // h})" for h in hs]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    band(ax[0], xs, g, VAL, C[0], "Val loss")
    for x, gg in zip(xs, g):
        ax[0].scatter([x] * len(gg), [VAL(r) for r in gg], s=12, color=C[0], alpha=0.5, zorder=3)
    baseline(ax[0])
    ax[0].set_xticks(xs, xl)
    ax[0].set(xlabel="헤드 수 (head_dim)", ylabel="Val loss (마지막)", title="② 헤드를 나누면 성능은?")
    ax[0].legend(fontsize=8)
    band(ax[1], xs, g, MS, C[2], "학습 시간")
    baseline(ax[1], MS)
    ax[1].set_xticks(xs, xl)
    ax[1].set(xlabel="헤드 수 (head_dim)", ylabel="ms / step", title="비용: 파라미터는 같고, 시간은?")
    ax[1].legend(fontsize=8)
    head(fig, "실험 2. 같은 크기(emb 128)에서 헤드는 몇 개로 나눌까?", f"많을수록 좋았다. 헤드 1 → 64개에서 Val loss 5.65 → 5.20. 파라미터는 {g[0][0]['params']:,}개로 같고, 시간은 15 → 125 ms/step. (시드 3개)")
    save(fig, "e4_2_fig2_heads.png")

# ---------------------------------------------------------------- ③ 학습하면서 비율 변화
r4 = pick(d=128, h=4, kv=4, seed=0)
if r4 and "sent_last" in r4[0]["log"][-1] and LABELS:
    log = r4[0]["log"]
    want = [1, 100, 300, 600, 1000, 1500]
    rows = [e for e in log if e["step"] in want] or log
    H = 4
    fig, ax = plt.subplots(1, H, figsize=(4.4 * H, 3.6), sharey=True)
    for h in range(H):
        mat = [e["sent_last"][0][h] for e in rows]
        ax[h].imshow(mat, cmap="Blues", vmin=0, vmax=0.6, aspect="auto")
        for a, row in enumerate(mat):
            for b, v in enumerate(row):
                if v >= 0.1:
                    ax[h].text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                               color="white" if v > 0.35 else INK)
        ax[h].set_xticks(range(len(LABELS)), LABELS, rotation=60, fontsize=7)
        ax[h].set_yticks(range(len(rows)), [f"{e['step']}스텝" for e in rows], fontsize=8)
        ax[h].set_title(f"헤드 {h + 1}", fontsize=10)
        ax[h].grid(False)
    head(fig, "실험 3. 헤드는 어떻게 서로 다른 것을 보게 되나? (헤드 4개, 시드 0)", f"1스텝에는 단어마다 0.1~0.2로 고르다가, 1,500스텝에는 헤드마다 다른 토큰에 0.2~0.34로 몰린다. (마지막 토큰 '{LABELS[-1]}'이 주는 비율)")
    save(fig, "e4_2_fig3_update.png")

# ---------------------------------------------------------------- ④ 분포 겹쳐 그리기
show = [h for h in (1, 4, 16) if pick(d=128, h=h, kv=h, seed=0)]
if show and LABELS:
    fig, ax = plt.subplots(2, len(show), figsize=(5.4 * len(show), 7.6), squeeze=False)
    for j, h in enumerate(show):
        r = pick(d=128, h=h, kv=h, seed=0)[0]
        cols = [C[0]] if h == 1 else [cm.viridis(i / max(1, h - 1)) for i in range(h)]
        for k, hd in enumerate(r["sentence"][0]):
            ax[0][j].plot(range(len(LABELS)), hd[-1], color=cols[k], lw=1.6, marker="o", ms=3, alpha=0.85)
        ax[0][j].set_xticks(range(len(LABELS)), LABELS, rotation=60, fontsize=7)
        ax[0][j].set(ylim=(0, 0.65), ylabel="가중치 (헤드마다 합 1)",
                     title=f"헤드 {h}개: 문장 하나, 마지막 토큰의 분포")
        prof = r["log"][-1]["heads"][0]["offset_profile"]
        for k, row in enumerate(prof):
            ax[1][j].plot(range(len(row)), row, color=cols[k], lw=1.4, alpha=0.85)
        ax[1][j].set(xlabel="몇 칸 앞 (0 = 자기 자신)", ylabel="평균 가중치",
                     title=f"헤드 {h}개: 검증 데이터 전체 평균 분포")
    head(fig, "실험 3. 헤드는 거리로 나뉘나, 내용으로 나뉘나? (위: 문장 하나 / 아래: 검증 데이터 평균)", "내용으로 나뉜다. 문장 하나에서는 헤드 16개의 최고점이 서로 다른 토큰(최대 0.62)에 있지만, 몇 칸 앞인지로 평균 내면 16개 선이 겹친다.")
    save(fig, "e4_2_fig4_overlay.png")

# ---------------------------------------------------------------- ④ 잘 나뉘었나
multi = [h for h in hs if h > 1]
if len(multi) >= 2:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    band(ax[0], list(range(len(multi))), [pick(d=128, h=h, kv=h) for h in multi],
         lambda r: r["log"][-1]["heads"][0]["pair_sim"], C[0], "헤드끼리 평균 유사도")
    ax[0].set_xticks(range(len(multi)), [str(h) for h in multi])
    ax[0].set(xlabel="헤드 수", ylabel="코사인 유사도 (1 = 같은 곳을 같은 비율로)", title="겹침: 헤드끼리 얼마나 같은 곳을 보나")
    for i, h in enumerate([h for h in hs]):
        for r in pick(d=128, h=h, kv=h):
            v = r["ablation"][0]
            ax[1].scatter([i] * len(v), v, s=14, color=C[0], alpha=0.55)
    ax[1].axhline(0, color=INK, lw=0.8)
    ax[1].set_xticks(range(len(hs)), [str(h) for h in hs])
    ax[1].set(xlabel="헤드 수 (점 하나 = 헤드 하나, 시드 3개)", ylabel="그 헤드를 끄면 Val loss 증가량",
              title="필요한가: 헤드 하나씩 끄기")
    head(fig, "실험 2 보조. 헤드끼리 겹치나, 다 필요한가?", "겹침(코사인 유사도)은 헤드 2~16개에서 0.27~0.28, 64개에서 0.37. 헤드 하나를 끄면 Val loss가 헤드 1개 +1.05, 16개 +0.02~0.06 오른다.")
    save(fig, "e4_2_fig5_split.png")

# ---------------------------------------------------------------- ⑤ K·V 공유
kvs = sorted({r["kv_heads"] for r in pick(d=128, h=4)}, reverse=True)
if len(kvs) >= 2:
    g = [pick(d=128, h=4, kv=kv) for kv in kvs]
    pct = [100 * x[0]["kv_cache_per_token"] / g[0][0]["kv_cache_per_token"] for x in g]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    band(ax, pct, g, VAL, C[0], "Val loss")
    baseline(ax)
    for x, kv, gg in zip(pct, kvs, g):
        ax.annotate(f"K·V 헤드 {kv}", (x, stat([VAL(r) for r in gg])[0]), textcoords="offset points",
                    xytext=(4, 8), fontsize=8)
    ax.invert_xaxis()
    ax.set(xlabel="KV 캐시 크기 (K·V 헤드 4개 = 100%)", ylabel="Val loss (마지막)")
    head(fig, "보조 실험. K·V를 공유하면 성능을 잃나?", "K·V 헤드 4 → 1개(캐시 25%)에서 Val loss 5.462 → 5.466. 시드 범위 안. (쿼리 헤드 4개, 시드 3개)")
    ax.legend(fontsize=8)
    save(fig, "e4_2_fig6_kv.png")

# ---------------------------------------------------------------- 규모 비교 (Smoke · Light · Basic)
SC = [("smoke", 64, 4, "Smoke (emb 64, 문맥 32, vocab 300, 문자 5천)"),
      ("light", 128, 4, "Light (emb 128, 문맥 128, vocab 1,000, 문자 10만)"),
      ("basic", 192, 6, "Basic (emb 192, 문맥 128, vocab 3,000, 문자 150만)")]
have = [sc for sc in SC if any(r.get("scale", "light") == sc[0] and r["d"] == sc[1] and r["heads"] > 0 for r in MHA)]
if len(have) >= 2:
    fig, ax = plt.subplots(1, len(have), figsize=(5.3 * len(have), 4.3), squeeze=False)
    BEST = lambda r: min(e["val"] for e in r["log"])
    for j, (name, d, h_task, title) in enumerate(have):
        rs = [r for r in MHA if r.get("scale", "light") == name and r["d"] == d and r["kv_heads"] == r["heads"]]
        heads = sorted({r["heads"] for r in rs if r["heads"] > 0})
        g = [[r for r in rs if r["heads"] == h] for h in heads]
        xs = list(range(len(heads)))
        band(ax[0][j], xs, g, VAL, C[0], "Val loss (마지막)")
        band(ax[0][j], xs, g, BEST, C[1], "Val loss (학습 중 최저)", marker="s")
        noatt = [r for r in rs if r["heads"] == 0]
        if noatt:
            m, lo, hi = stat([BEST(r) for r in noatt])
            ax[0][j].axhspan(lo, hi, color=MUTED, alpha=0.2, lw=0)
            ax[0][j].axhline(m, color=MUTED, lw=1.5, ls="--", label="어텐션 없음 (최저)")
        if h_task in heads:
            ax[0][j].axvline(heads.index(h_task), color=INK, lw=0.8, ls=":", label=f"과제 헤드 수 {h_task}")
        ax[0][j].set_xticks(xs, [f"{h}\n(D {d // h})" for h in heads])
        n_seed = max(len(x) for x in g)
        ax[0][j].set(xlabel="헤드 수 (head_dim)", ylabel="Val loss", title=f"{title}\n시드 {n_seed}개")
        ax[0][j].legend(fontsize=7)
    head(fig, "실험 5-1. 언제 셀프 어텐션이 의미가 있나? (과제 규모별)", "Smoke(바이트 조각)는 어텐션 없음 3.32가 최저. Light는 헤드 8개부터, Basic은 16개에서 어텐션 없음보다 낮다. 지금 토큰으로 정해지면 어텐션이 쓸 곳이 없다.")
    save(fig, "e4_2_fig7_scale.png")

# ---------------------------------------------------------------- 5-2 토큰별 (e4_2_token_gain.py 결과)
TG = OUT / "e4_2_token_gain.json"
if TG.exists():
    G = json.loads(TG.read_text())
    bk = G["by_kind"]; kinds = sorted(bk, key=lambda k: -bk[k]["gain"]); pos = G["pos_gain"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    vals = [bk[k]["gain"] for k in kinds]
    ax[0].barh(range(len(kinds)), vals, color=[C[0] if v > 0 else C[4] for v in vals])
    ax[0].set_yticks(range(len(kinds)), [f"{k} (n={bk[k]['n']:,})" for k in kinds]); ax[0].invert_yaxis()
    ax[0].axvline(0, color=INK, lw=0.8)
    for i, v in enumerate(vals):
        ax[0].text(v, i, f" {v:+.2f}", va="center", fontsize=9)
    ax[0].set(xlabel="도움 = 어텐션 없음 loss − 헤드 16개 loss", title="토큰 종류별")
    w = 8
    sm = [sum(pos[max(0, i - w): i + 1]) / len(pos[max(0, i - w): i + 1]) for i in range(len(pos))]
    ax[1].plot(range(len(pos)), pos, color="#adb5bd", lw=1, label="위치별")
    ax[1].plot(range(len(pos)), sm, color=C[0], lw=2, label="이동 평균 (9칸)")
    ax[1].axhline(0, color=INK, lw=0.8)
    ax[1].set(xlabel="창 안의 위치 (= 볼 수 있는 앞 토큰 수)", ylabel="도움 평균", title="볼 수 있는 앞 토큰 수별")
    ax[1].legend(fontsize=8)
    head(fig, "실험 5-2. 리뷰의 어떤 토큰에서 셀프 어텐션이 도움이 되나? (Light, 어텐션 없음 vs 헤드 16개, 시드 0)",
         f"앞 토큰 15개 이상부터 이득(40개 이후 +0.2~0.25), 10개 미만은 손해(최대 {min(pos):.1f}). 공백 {bk['공백']['gain']:+.2f}, 단어 첫 조각 {bk['단어 첫 조각']['gain']:+.2f}, 단어 안 조각 {bk['단어 안 조각']['gain']:+.2f}.")
    save(fig, "e4_2_fig9_token_gain.png")

print("저장:", ", ".join(saved) if saved else "(그릴 결과 없음)")
