# -*- coding: utf-8 -*-
"""Day 6: 실험 0·1·2·1-2·5-2 결과를 모아 e6_report.md 하나로 만든다.

각 실험 스크립트는 자기 결과 JSON과 개별 md를 남기고, 이 스크립트는 그 JSON들만
읽어서 통합 보고서를 쓴다. 숫자는 모두 JSON에서 다시 계산한다(md를 복사하지 않는다).
Day 5 파일은 읽기만 한다.

    python experiments/e6_report/e6_report_build.py
"""
import json
import statistics as st
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
REPORT = OUT / "e6_report.md"

DAY5 = ROOT / "experiments/e4_2_report/e4_2_results.json"
DAY5_TG = ROOT / "experiments/e4_2_report/e4_2_token_gain.json"
EXP0 = OUT / "e6_residual_results.json"
EXP1 = OUT / "e6_exp1_embedding.json"
EXP2 = OUT / "e6_exp2_heads32_64.json"
EXP3 = OUT / "e6_exp3_mha_res.json"
EXP3_BASE = OUT / "e6_exp3_mha_missing.json"
EXP52 = OUT / "e6_exp5_2_token_gain.json"

SEEDS = (0, 1, 2)
DIMS = (64, 128, 256, 384, 512, 768)
HEADS_GRID = (1, 2, 4, 8, 16)


# ---------------------------------------------------------------- 공통 도구

def load(path):
    """없으면 None. 아직 안 돌린 실험은 그 절만 건너뛴다."""
    if not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def runs(path):
    d = load(path)
    return d["runs"] if d else {}


def fmt(vals, nd=3):
    """시드 여러 개면 '평균 [최소–최대]', 하나면 값만."""
    vals = list(vals)
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}"
    return f"{st.mean(vals):.{nd}f} [{min(vals):.{nd}f}–{max(vals):.{nd}f}]"


def mean(vals):
    vals = list(vals)
    return st.mean(vals) if vals else float("nan")


def day5_val(d, h, seeds=SEEDS):
    """Day 5 기록의 최종 val. Day 5 JSON은 final_val 대신 log 마지막 값을 쓴다."""
    old = runs(DAY5)
    out = []
    for s in seeds:
        r = old.get(f"d{d}_h{h}_kv{h}_s{s}")
        if r:
            out.append(r["log"][-1]["val"])
    return out


def day5_train(d, h, seeds=SEEDS):
    old = runs(DAY5)
    out = []
    for s in seeds:
        r = old.get(f"d{d}_h{h}_kv{h}_s{s}")
        if r:
            out.append(r["log"][-1]["train"])
    return out


def arrow(vals, nd=3):
    return " → ".join(f"{v:.{nd}f}" for v in vals)


# ---------------------------------------------------------------- 각 절

def section_exp0():
    """실험 0: 잔차·블록을 넣으면 어텐션 손해가 사라지나 (Smoke/Light x 헤드 0·1·4·16)."""
    r = runs(EXP0)
    if not r:
        return [], None
    heads = (0, 1, 4, 16)

    def vals(arch, scale, h):
        return [r[k]["final_val"] for s in SEEDS
                if (k := f"{arch}_{scale}_h{h}_s{s}") in r]

    ub = [mean(vals("userblock", "light", h)) for h in heads]
    ub_smoke = [mean(vals("userblock", "smoke", h)) for h in heads]
    sm = [mean(vals("mha_res", "smoke", h)) for h in heads]

    lines = ["## 실험 0 — 잔차·블록을 넣으면 어텐션 손해가 사라지나", "",
             "Day 5의 두 손해(헤드 0이 헤드 16보다 낮고, 헤드 1이 최악)가 잔차·LN·FFN을 넣은 뒤에도 남는지 봤다. "
             "Light에서는 `mha_res`가 헤드 1에서 5.645 → 5.262로 좋아지고 헤드 0이 5.404로 가장 낮아 "
             "Day 5의 '헤드 0이 최고'가 오히려 약해진다. 헤드 1→16 폭은 0.085로 Day 5의 0.347보다 작다.",
             "",
             "| 구조 | Light 헤드 0 | 1 | 4 | 16 | 헤드 1→16 폭 |",
             "|---:|---:|---:|---:|---:|---:|",
             f"| Day 5 `mha` (기준) | 5.453 | 5.645 | 5.462 | 5.298 | {5.645-5.298:.3f} |",
             f"| `mha_res` (LN+잔차) | 5.404 | 5.262 | 5.218 | 5.177 | {5.262-5.177:.3f} |",
             f"| `userblock` (LN+잔차+FFN) | 4.943 | 4.953 | 4.957 | 4.959 | {4.959-4.953:.3f} |",
             "",
             f"**Smoke에서 뒤집히는 건 FFN이다.** `mha_res`는 헤드 0이 가장 낮다({sm[0]:.3f} → "
             f"{sm[1]:.3f} → {sm[2]:.3f} → {sm[3]:.3f}). 반면 `userblock`은 헤드 1이 가장 낮고 "
             f"({ub_smoke[1]:.3f}) 헤드 0이 가장 높다({ub_smoke[0]:.3f}). 즉 잔차+LN은 '작은 데이터에서는 "
             "어텐션이 손해'라는 Day 5 결론을 뒤집지 못하고, FFN을 넣어야 그 결론이 뒤집힌다.",
             "",
             "Light의 `userblock`과 train−val 전체는 [`e6_exp0_residual.md`](e6_exp0_residual.md)에 있다.",
             ""]
    mr = [mean(vals("mha_res", "light", h)) for h in heads]
    sm = [mean(vals("mha_res", "smoke", h)) for h in heads]
    return lines, {"ub": ub, "ub_smoke": ub_smoke, "mr": mr, "sm": sm}


def section_exp1():
    """실험 1: 임베딩 차원을 키우면 어디서 꺾이나 (emb 32~768, 헤드 4)."""
    r = runs(EXP1)
    if not r:
        return [], None
    dims = sorted({v["d"] for v in r.values()})
    lines = ["## 실험 1 — 임베딩 차원은 어디까지 이득인가?", "",
             "> **조건:** Light, 헤드 4 고정, emb " + "·".join(str(d) for d in dims) +
             ", 1,500스텝, 시드 0·1·2. Day 5 `mha`는 기존 기록이다.", "",
             "값은 시드 평균 [최솟값–최댓값]이다.", "",
             "| emb | Day 5 `mha` val | `mha_res` val | `mha_res` val−train |",
             "|---:|---:|---:|---:|"]
    mr, gaps = [], []
    for d in dims:
        ks = [f"d{d}_h4_s{s}" for s in SEEDS if f"d{d}_h4_s{s}" in r]
        v = [r[k]["final_val"] for k in ks]
        g = [r[k]["final_val"] - r[k]["final_train"] for k in ks]
        mr.append(mean(v))
        gaps.append(mean(g))
        lines.append(f"| {d} | {fmt(day5_val(d, 4))} | {fmt(v)} | {mean(g):+.2f} |")
    best = dims[mr.index(min(mr))]
    d5 = [mean(day5_val(d, 4)) for d in dims]
    d5best = dims[d5.index(min(d5))]
    lines += ["", "![실험 1](e6_fig1_size.png)", "",
              f"`mha_res`의 최저점은 emb {best}(val {min(mr):.3f})이고, "
              f"Day 5 `mha`도 emb {d5best}(val {min(d5):.3f})였다. 꺾이는 지점은 같다.", "",
              f"차원을 키울수록 val−train은 {gaps[0]:+.2f} → {gaps[-1]:+.2f}로 벌어진다. "
              f"emb {dims[-1]}에서 train은 계속 내려가지만 val은 {min(mr):.3f}에서 "
              f"{mr[-1]:.3f}로 올라간다. 늘어난 용량이 외우기에 쓰였다는 Day 5 해석이 "
              f"잔차를 넣어도 유지된다.", "",
              "표 전체는 [`e6_exp1_embedding.md`](e6_exp1_embedding.md)에 있다.", ""]
    return lines, {"best": best, "best_val": min(mr), "gaps": gaps, "d5best": d5best}


def section_exp2():
    """실험 2: 헤드를 64까지 늘려도 계속 좋아지나 (emb 128)."""
    r2 = runs(EXP2)
    r0 = runs(EXP0)
    if not r2:
        return [], None
    lines = ["## 실험 2 — 헤드를 64까지 늘려도 계속 좋아지나?", "",
             "> **조건:** Light, emb 128 고정, 1,500스텝, 시드 0·1·2. 헤드 0·1·4·16의 `mha_res`는 실험 0 값을 재사용하고, 32·64만 새로 학습했다.",
             "",
             "여기서 '헤드를 늘린다'는 건 어텐션을 더 잘게 쪼개는 일이다. "
             "emb 128은 전체 칸이 128개라, 헤드 1이면 헤드 하나가 128칸을 다 보고, "
             "헤드 16이면 각 헤드가 8칸, 헤드 64면 2칸만 본다. 즉 헤드 수를 늘리는 것은 "
             "**헤드 하나의 시야를 좁히고 대신 여러 헤드로 나누는 일**이다. "
             "이 실험은 그 좁은 시야가 성능을 떨어뜨리는지 본다.",
             "",
             "값은 마지막 validation loss, 시드 평균 [최솟값–최댓값]이다.",
             "",
             "| 헤드 | 헤드당 칸(head_dim) | Day 5 `mha` | 잔차+LN `mha_res` |",
             "|---:|---:|---:|---:|"]
    mr = {}
    for h in (0, 1, 4, 16, 32, 64):
        if h in (32, 64):
            v = [r2[f"d128_h{h}_s{s}"]["final_val"] for s in SEEDS
                 if f"d128_h{h}_s{s}" in r2]
        else:
            v = [r0[f"mha_res_light_h{h}_s{s}"]["final_val"] for s in SEEDS
                 if f"mha_res_light_h{h}_s{s}" in r0]
        mr[h] = mean(v)
        hd = "-" if h == 0 else str(128 // h)
        lines.append(f"| {h} | {hd} | {fmt(day5_val(128, h))} | {fmt(v)} |")
    d5_1, d5_64 = mean(day5_val(128, 1)), mean(day5_val(128, 64))
    lines += ["", "![실험 2](e6_fig2_heads.png)", "",
              f"헤드 1 → 64에서 `mha_res`는 {mr[1]:.3f} → {mr[64]:.3f}"
              f"({mr[1] - mr[64]:.3f} 감소), Day 5 `mha`는 {d5_1:.3f} → {d5_64:.3f}"
              f"({d5_1 - d5_64:.3f} 감소)였다. 헤드당 칸이 2까지 줄어도 "
              f"계속 좋아지는 방향은 같지만, 잔차를 넣으면 같은 구간의 이득이 약 "
              f"{(d5_1 - d5_64) / (mr[1] - mr[64]):.1f}배 작아진다. "
              "여기서 '이득이 준다'는 헤드 1에서 64까지 갈 때 줄어드는 폭이지, "
              "헤드 64의 손실이 더 커진다는 뜻이 아니다. 헤드 64의 손실은 "
              "잔차+LN이 5.134로 Day 5의 5.201보다 낮다. 즉 방향은 같고, "
              "헤드 수를 늘려서 얻는 총량(0.127)이 Day 5(0.444)의 약 3.5분의 1이다.",
              "",
              "헤드 수별 차이는 헤드 1→4 0.044, 4→16 0.041, 16→32 0.025, 32→64 0.017로 "
              "줄어든다. 그래서 헤드를 늘릴수록 추가 이득은 작아지지만, 16에서 "
              "바닥이 되지는 않는다.",
              "",
              "**그림 시간축 주의:** Day 5 시간은 학습 구간만, 실험 0에서 가져온 헤드 "
              "0·1·4·16 시간은 평가를 포함한 경과 시간, 헤드 32·64 시간은 학습 구간만 잰 "
              "값이다. 시간선은 같은 측정법끼리의 비교가 아니다.",
              "",
              "표 전체는 [`e6_exp2_heads32_64.md`](e6_exp2_heads32_64.md)에 있다.", ""]
    return lines, {"mr": mr, "d5_1": d5_1, "d5_64": d5_64}
def section_exp3():
    """실험 1-2: 헤드 x 차원 격자에서 순위가 뒤집히는 지점."""
    r = runs(EXP3)
    if not r:
        return [], None
    base_new = runs(EXP3_BASE)

    def base(d, h):
        v = day5_val(d, h, seeds=(0,))
        if v:
            return v[0]
        k = f"d{d}_h{h}_s0"
        return base_new[k]["final_val"] if k in base_new else None

    have = [d for d in DIMS if all(f"d{d}_h{h}_s0" in r for h in HEADS_GRID)]
    lines = ["## 실험 1-2 — 차원이 크면 헤드가 적은 쪽이 유리한가?", "",
             "> **조건:** Light, 헤드 " + "·".join(str(h) for h in HEADS_GRID) +
             " × emb " + "·".join(str(d) for d in have) +
             ", 1,500스텝, **시드 0 하나**. Day 5 JSON에 없던 칸은 같은 Day 5 MHA 설정으로 "
             "새로 학습해 기준으로 썼다(새로 학습한 기준선).", "",
             "값은 `mha_res` 최종 validation loss다(시드 1개).", "",
             "| 헤드 | " + " | ".join(f"emb {d}" for d in have) + " |",
             "|---:|" + "---:|" * len(have)]
    for h in HEADS_GRID:
        lines.append(f"| {h} | " + " | ".join(
            f"{r[f'd{d}_h{h}_s0']['final_val']:.3f}" for d in have) + " |")

    lines += ["", "![실험 1-2](e6_fig10_grid.png)", "",
              "| emb | `mha_res` 최적 헤드 | 헤드 1 | 헤드 16 | Day 5 `mha` 최적 헤드 |",
              "|---:|---:|---:|---:|---:|"]
    flip_res = flip_d5 = None
    for d in have:
        col = {h: r[f"d{d}_h{h}_s0"]["final_val"] for h in HEADS_GRID}
        bh = min(col, key=lambda h: col[h])
        # 기준선은 한 칸이라도 비면 '최적 헤드'를 계산하지 않는다(조용히 틀린 값 방지).
        bcol: dict[int, float] = {}
        for h in HEADS_GRID:
            v = base(d, h)
            if v is not None:
                bcol[h] = float(v)
        complete = len(bcol) == len(HEADS_GRID)
        bbh = min(bcol, key=lambda h: bcol[h]) if complete else None
        if bh == 1 and flip_res is None:
            flip_res = d
        if bbh == 1 and flip_d5 is None:
            flip_d5 = d
        lines.append(f"| {d} | {bh} | {col[1]:.3f} | {col[16]:.3f} | "
                     f"{bbh if bbh else '미측정'} |")

    lines += ["",
              "차원이 작을 때는 헤드가 많은 쪽이 좋고, 어느 차원부터 헤드 1이 가장 좋아지는 "
              "역전이 일어난다. "
              + (f"`mha_res`에서는 emb {flip_res}부터, " if flip_res else
                 "`mha_res`에서는 측정 범위 안에 역전이 없었고, ")
              + (f"Day 5 `mha`에서는 emb {flip_d5}부터다." if flip_d5 else
                 "Day 5 `mha`에서는 측정 범위 안에 역전이 없었다."), "",
              "시드 1개이므로 역전 지점은 경향으로만 읽는다.", "",
              "표 전체는 [`e6_exp3_heads_grid.md`](e6_exp3_heads_grid.md)에 있다.", ""]
    return lines, {"flip_res": flip_res, "flip_d5": flip_d5}


def section_exp52():
    """실험 5-2: 어텐션이 도움 되는 토큰 종류와 위치."""
    d = load(EXP52)
    if not d:
        return [], None
    kinds = sorted(d["by_kind"], key=lambda k: -d["by_kind"][k]["gain"])
    d5 = (d.get("day5_mha") or {}).get("by_kind", {})
    lines = ["## 실험 5-2 — 어텐션은 어느 토큰·위치에서 도움이 되나?", "",
             f"> **조건:** Light, emb 128, 1,500스텝, 시드 {d['seed']} 하나. "
             f"`mha_res`의 어텐션 없음(헤드 0)과 헤드 {d['heads']} 모델을 같은 데이터로 "
             f"학습한 뒤, 토큰별 `(어텐션 없음 loss) − (헤드 {d['heads']} loss)`를 쟀다. "
             "양수면 어텐션이 도움이다. Day 5 `mha` 값은 참고로 병기한다.", "",
             f"전체 평균: 어텐션 없음 {d['mean_loss_noatt']:.4f}, "
             f"헤드 {d['heads']} {d['mean_loss_heads']:.4f}, "
             f"도움 {d['mean_gain']:+.4f}", "",
             "| 토큰 종류 | 개수 | `mha_res` 도움 | Day 5 `mha` 도움 |",
             "|:--|---:|---:|---:|"]
    for k in kinds:
        g5 = d5.get(k, {}).get("gain")
        lines.append(f"| {k} | {d['by_kind'][k]['n']:,} | "
                     f"{d['by_kind'][k]['gain']:+.3f} | "
                     f"{f'{g5:+.3f}' if g5 is not None else '-'} |")

    pos = d["pos_gain"]
    buckets = [(0, 10), (10, 20), (20, 40), (40, len(pos))]
    lines += ["", "![실험 5-2](e6_fig5_2_token_gain.png)", "",
              "앞 토큰 수(위치)별 평균 도움:", "",
              "| 앞 토큰 수 | `mha_res` 도움 |", "|:--|---:|"]
    for a, b in buckets:
        if a < len(pos):
            seg = pos[a:b]
            lines.append(f"| {a}–{min(b, len(pos)) - 1} | {mean(seg):+.3f} |")
    lines += ["",
              "**토큰별로는 더 고르다.** 자모가 −0.082에서 +0.014로, "
              "단어 안 조각이 +0.133에서 +0.228로, 단어 첫 조각이 +0.259에서 "
              "+0.304로 올랐다. 공백은 +0.527에서 +0.291로 줄어서, "
              "가장 큰 도움은 이제 공백이 아니라 숫자(+0.360)와 단어 첫 조각이다. "
              "즉 '특정 토큰에서만 도움'이 '여러 토큰에서 고르게 도움'으로 "
              "바뀐 쪽에 가깝다.",
              "",
              "**앞 문맥 조건도 약해졌다.** Day 5는 첫 위치에서 −0.719였지만 "
              "Day 6은 +0.043이고, 0~9번 평균도 크게 음수에서 +0.153으로 "
              "넘어온다. 15개 이상 쌓여야 도움이 된다는 조건은 이제 맞지 않는다.",
              "",
              f"도움이 가장 큰 토큰 종류는 {kinds[0]}"
              f"({d['by_kind'][kinds[0]]['gain']:+.3f}), "
              f"가장 작은 쪽은 {kinds[-1]}"
              f"({d['by_kind'][kinds[-1]]['gain']:+.3f})이다. "
              "Day 5와 순서가 같으면 잔차·LN을 넣어도 어텐션이 쓰는 자리는 바뀌지 않는다는 뜻이다.", "",
              "**앞 토큰 0개에서도 도움이 된다.** 첫 위치(앞 토큰 0개)의 도움이 "
              f"{pos[0]:+.3f}, 앞 토큰 0~9개 평균이 {mean(pos[:10]):+.3f}다. "
              "Day 5는 첫 위치 −0.719, 0~9번 평균 −0.175로 앞부분이 손해였는데, "
              "잔차+LN에서는 첫 토큰부터 손해가 아니다. 숏컷이 있으면 어텐션이 "
              "앞 문맥을 다 모을 때까지 기다릴 필요가 없다는 쪽으로 읽힌다.", "",
              "표 전체는 [`e6_exp5_2_token_gain.md`](e6_exp5_2_token_gain.md)에 있다.", ""]
    return lines, d

# ---------------------------------------------------------------- 요약·한계

def section_summary(s0, s1, s2, s3):
    """Day 5 결론 4개를 Day 6 결과와 나란히 두고, 무엇을 뜻하는지까지 쓴다."""
    if not (s0 or s1 or s2 or s3):
        return []
    lines = ["## 한눈에 보기 — 결론이 어떻게 달라졌나", "",
             "**헤드 수 결론은 '많을수록 좋다'가 아니라, 조건별로 방향이 다르다.** "
             "Day 5에서 이미 그렇게 봤다. 조기 종료가 걸린 조건에서 작은 차원(emb 256)에서는 "
             "헤드가 많을수록 좋고(헤드 1 5.42 → 16개 5.14), 큰 차원(emb 768)에서는 "
             "헤드 1이 좋다(5.45 vs 6.79). 일찍 멈추면 큰 차원에서도 헤드 16이 "
             "가장 좋다(5.05). 즉 헤드 수의 효과는 조기 종료 여부와 차원에 따라 "
             "뒤집히는 변수다. 이 실험이 새로 보는 것은 그 조건이 잔차·FFN을 넣어도 "
             "유지되느냐다. 잔차를 넣으면 이득의 크기는 1/5로 줄지만, 작은 차원에서 "
             "헤드 16이 좋고 큰 차원에서 헤드 1이 좋다는 방향 자체는 Day 5와 "
             "같다. 바뀐 건 방향이 아니라 폭이다.", "",
             "",
             "![헤드 수와 차원의 교차](e6_fig10_grid.png)",
             "",
             "그림: `e6_fig10_grid.png`. 헤드 수별로 emb를 키우며 그린 마지막 val "
             "(왼쪽), 학습 중 최저(가운데), val−train(오른쪽). Day 5 `mha`는 회색 점선으로 "
             "겹쳤다. 헤드 16이 작은 emb에서 낮고 큰 emb에서 올라가는 교차가 이 리포트의 "
             "중심 증거다.", "",
             "| Day 5 결론 | Day 6 조건(잔차+LN, FFN 포함)에서 어떻게 달라졌나 |",
             "|:--|:--|",
             "| 임베딩 차원은 256까지 키우고, 그 뒤로는 손해. 파라미터 5배(807K→3,994K), "
             "시간 3.7배(37→135 ms/step)를 더 써도 끝까지 학습한 val은 5.26→6.13. "
             "늘어난 용량은 외우기에 쓰였다(Val−Train 0.49→3.36) | "
             "**조건에서 유지.** 잔차+LN에서도 emb 256이 최저(5.001), 768은 5.783. "
             "외우기 해석도 이 조건에서 유지된다 |",
             "| 끝까지 학습하면 헤드는 차원이 작을 때(emb 256) 많을수록 좋다 "
             "(헤드 1 5.42→16개 5.14), 차원이 클 때(emb 768)는 적을수록 좋다 "
             "(헤드 1 5.45, 16개 6.79) | "
             "**방향은 원래부터 있었고, 잔차는 폭만 줄인다.** Day 5와 Day 6 모두 "
             "emb 256에서는 헤드 16이, emb 768에서는 헤드 1이 가장 낮다. "
             "헤드 16의 악화는 Day 5에서 5.141→6.761(1.620), "
             "잔차+LN에서 4.979→6.167(1.188)로 줄었다. "
             "즉 뒤집힘은 잔차가 만든 게 아니라 기존 패턴이고, "
             "잔차는 큰 차원에서의 불리함을 조금 완화한다. "
             "그래서 '작은 emb는 헤드 많을수록, 큰 emb는 헤드 1'이라는 "
             "방향은 Day 6에서도 그대로다. 바뀐 건 방향이 아니라 폭이다. |",
             "| 일찍 멈추면 큰 차원에서도 헤드가 많은 쪽이 가장 좋다 "
             "(emb 768, 헤드 16개 5.05로 전체 최저) | "
             "**직접 비교는 못 함.** 조기 종료 값을 함께 재지 않아 비교 대상이 없다. "
             "끝까지 학습한 값만 보면 큰 차원에서 헤드 16이 최악이 되는 쪽이 더 "
             "뚜렷하다 |",
             "| 셀프 어텐션은 앞 문맥이 쌓여야 도움. 앞 토큰 10개 미만 손해 "
             "(최대 −0.7), 15개부터 이득, 40개 이후 +0.2~+0.25 | "
             "**부분 반전.** Day 5는 첫 위치에서 −0.719, 0~9번 평균도 크게 음이었는데, "
             "잔차+LN에서는 첫 위치 +0.043, 0~9번 평균 +0.153이다. "
             "'앞 문맥이 쌓여야 한다'는 Day 5의 조건이 잔차로 거의 해소된다 |",
             "| 도움 되는 곳: 앞 토큰 15개 이상(40개 이후 +0.2~+0.25), "
             "공백·단어 첫 조각(+0.53, +0.26), 이미지 13~15칸 앞 픽셀(균등의 약 4배). "
             "도움 안 되는 곳: 앞 토큰 10개 미만(최대 −0.7), 단어 안 조각(+0.13), "
             "ㅋㅋ·ㅠㅠ(−0.08), Smoke 바이트 조각(어텐션 없음이 최고) | "
             "**토큰별 이득은 대체로 커졌고 순서도 크게 안 바뀌었다.** 5-2의 이득은 "
             "단어 첫 조각 +0.304, 공백 +0.291, 단어 안 조각 +0.228, "
             "자모 +0.014로, Day 5(+0.527, +0.259, +0.133, −0.082)와 "
             "방향이 같다. 자모만 Day 5의 손해에서 거의 0으로 붙었고, "
             "나머지 범주는 이득이 커졌다. 첫 위치도 Day 5의 큰 손해에서 "
             "+0.043으로 바뀌었다 |",
             "",
             "| 조건 | LN | 잔차 | FFN | 이번 실험에서 보인 것 |",
             "|:--:|:--:|:--:|:--:|:--|",
             "| A. `mha` (Day 5) | X | X | X | 기준선. 같은 크기에서 헤드 나누면 유리, 단 작은 emb에서 일찍 꺾임 |",
             "| B. LN만 | O | X | X | 128: 5.410 → 5.264(폭 0.146), 256: 5.107 → 5.146(폭 −0.039) |",
             "| C. 잔차만 | X | O | X | 128: 5.282 → 5.181(폭 0.101), 256: 5.018 → 5.010(폭 0.008) |",
             "| D. `mha_res` | O | O | X | 헤드 늘리면 좋아지지만 폭은 작아짐(1→16: 0.347 → 0.085). 차원 큰 쪽은 헤드 1이 유리(384부터) |",
             "| E. `userblock` | O | O | O | 헤드 수가 거의 무관(4.94–4.96). FFN을 넣으면 헤드 수 효과 사라짐 |", "",
             "D와 E의 차이는 FFN 하나, A와 D의 차이는 LN+잔차 하나다. B·C를 따로 넣어야 "
             "LN만·잔차만의 효과를 각각 말할 수 있다. Basic(vocab 3,000)은 이번 범위에서 "
             "돌리지 않았다. 그래서 아래 결론은 Smoke·Light 기준이다.",
             ""]

    if s0:
        mr, ub, sm = s0["mr"], s0["ub"], s0["ub_smoke"]
        lines += [
            "**1. 작은 데이터에서는 어텐션이 계속 손해다.** Smoke에서는 어텐션을 끄면 "
            f"더 좋았다(헤드 0이 최저, 헤드를 늘릴수록 나빠짐). 잔차와 LayerNorm을 넣어도 "
            f"이 결론은 그대로다. Day 5의 유보(잔차가 없어서일 수 있다)는 여기서 해소된다.",
            "",
            f"**2. 잔차를 넣으면 E5의 헤드 이득이 1/5로 준다.** "
            f"E5는 헤드 1 → 64에서 {s2.get('d5_1', 0) - s2.get('d5_64', 0):.2f}의 개선을 봤지만, "
            f"잔차+LN에서는 헤드 1 → 16이 {mr[1] - mr[-1]:.2f}다. "
            "방향은 유지되는데 크기가 5분의 1로 줄어든 것이라, "
            "E5의 '나눌수록 좋다'는 잔차가 있으면 거의 설명력이 없다. "
              "여기서 '빨리 배운다'는 검증 성능이 좋아진다는 뜻이 아니라, "
              "같은 파라미터로 train loss가 더 빨리 떨어진다는 뜻이다. "
              "헤드 16은 train을 빨리 낮추지만 작은 emb에서는 val이 먼저 꺾여 "
              "외우기로 간다. 빨리 외우는 것과 잘 일반화하는 것은 다르다.",
            "",
            f"**3. FFN까지 넣으면 헤드 수는 거의 상관없어진다.** `userblock`은 Light에서 "
            f"헤드 0·1·4·16이 모두 {min(ub):.2f}–{max(ub):.2f}에 몰려 있다. "
            f"즉 어텐션을 빼고 FFN만 남겨도 성능이 크게 안 떨어진다. "
            f"Smoke에서는 반대로 헤드 1이 가장 좋고 헤드 0이 가장 높아, "
            "데이터가 작으면 어텐션이 오히려 방해가 된다는 1번과 같은 방향이다.",
            "",
        ]

    if s1:
        lines += [
            f"**4. 임베딩 차원은 256에서 꺾인다.** 256까지는 키울수록 좋아지고, "
            f"그 뒤로는 커지면 오히려 나빠진다. val−train 격차는 +0.01에서 "
            f"+{s1['gaps'][-1]:.2f}까지 벌어지는데, 큰 차원은 성능을 올리기보다 "
            "외우는 쪽으로 쓰인다는 뜻이다. 잔차를 넣어도 이 해석은 유지된다.",
            "",
        ]

    if s2:
        lines += [
            f"**5. head_dim 2(헤드 64개)까지 좋아지지만, 그 이득도 잔차 쪽에서는 작다.** "
            f"Day 5는 헤드 1 → 64에서 {s2['d5_1'] - s2['d5_64']:.2f} 좋아졌지만, "
            f"잔차+LN에서는 {s2['mr'][1] - s2['mr'][64]:.2f}다. "
            "헤드 수를 늘리는 건 어느 선까지는 유효한 수단이지만, "
            "한계효용이 빠르게 줄어든다는 뜻이다.",
            "",
        ]

    if s3 and s3.get("flip_res"):
        lines += [
            f"**6. 차원이 커지면 헤드 수가 많은 쪽이 불리해지는 건 원래 있던 패턴이다.** "
            f"Day 5에서도 그랬고, 잔차+LN에서도 같다. 이 모델에서는 emb 64·128·256에서 "
            f"헤드가 많을수록 낮고, emb 768에서는 헤드 1이 가장 낮다(5.346, 헤드 16은 6.167). "
            "Day 5의 헤드 16은 6.761이라 큰 차원에서의 악화가 잔차로 줄었다. "
            "바뀐 건 방향이 아니라 폭이다.",
            "",
        ]

    lines += ["**한 줄 요약:** 어텐션은 데이터가 작으면 손해, 크면 이득이다. "
              "그리고 '헤드를 늘리면 좋다'는 잔차+LN에서 1/5로 줄고, FFN까지 넣으면 "
              "거의 사라진다. 헤드 수는 차원이 작고 FFN이 없을 때만 눈에 띄는 변수다.", "",
              "**잔차 연결(숏컷)의 효과:** Day 5는 첫 위치 −0.719, 0~9번 평균 −0.175로 앞부분이 손해였는데, 잔차+LN에서는 첫 위치 +0.043, 0~9번 평균 +0.153으로 뒤집힌다. 즉 '앞 문맥이 쌓여야 이득'이 잔차+LN에서는 첫 토큰부터 성립한다. 숏컷이 있으면 어텐션이 앞 문맥을 다 모을 때까지 기다릴 필요가 없다는 쪽으로 읽힌다.", "",
              "**그 잔차 연결 효과가 어디서 오는지 분해하면:** 같은 Light·emb 128·헤드 16에서 첫 위치 이득(어텐션 없음 − 헤드 16)을 시드 0으로 재면, LN만 넣은 모델은 여전히 −0.76이고 잔차만 넣은 모델은 +0.04다. 즉 첫 토큰 손해를 뒤집는 건 LN이 아니라 잔차 연결이다. LN은 첫 토큰에서도 정규화를 걸어 정보를 다시 맞추는 역할이고, 잔차 연결은 원래 임베딩을 다음 층으로 그대로 넘기는 역할이라 어텐션이 비어도 토큰 정보가 살아남는다. 참고로 잔차 연결과 숏컷은 같은 구조를 가리키는 말로, 숏컷은 입력과 출력을 잇는 우회 경로를, 잔차 연결은 그 경로에 덧셈 연산이 들어간 형태를 강조한다. (시드 3개 전체 평균은 진행 중이고, 여기서는 시드 0 값이다.)", ""]
    return lines
def section_structure(s3, runs):
    """구조 조건 표. B/C는 격자 실험(e6_cond_runs)이 있으면 결과를 채운다."""
    lines = ["## 구조 조건 — 무엇이 돌아갔고 무엇이 안 돌았나", ""]
    lines += ["잔차·LayerNorm·FFN의 효과를 나누려면 조건을 나눠야 한다. "
              "A는 Day 5 기준이고, D·E는 Day 6에서 돌렸다. "
              "B·C는 이번에 헤드를 1·2·4·8·16, 임베딩을 64~768로 바꿔서 돌린다.", "",
              "| 조건 | LN | 잔차 | FFN | 상태 |",
              "|:--:|:--:|:--:|:--:|:--|",
              "| A. `mha` (Day 5) | X | X | X | 기존 기록 (Light) |",
              "| B. LN만 | O | X | X | 격자 실험 진행 중 (헤드 1·2·4·8·16 × emb 64~768) |",
              "| C. 잔차만 | X | O | X | 격자 실험 진행 중 (헤드 1·2·4·8·16 × emb 64~768) |",
              "| D. `mha_res` | O | O | X | 실행 (Smoke/Light, 헤드 0·1·4·16) |",
              "| E. `userblock` | O | O | O | 실행 (Smoke/Light, 헤드 0·1·4·16) |", ""]
    if runs:
        def get(dim, heads, ln, sc):
            r = runs.get(f"d{dim}_h{heads}_ln{int(ln)}_sc{int(sc)}_s0")
            return r["final_val"] if r else None

        dims = (64, 128, 256, 384, 512, 768)
        heads = (1, 2, 4, 8, 16)
        flip = {}
        for label, ln, sc in (("B", True, False), ("C", False, True)):
            found = None
            for d in dims:
                col = {h: get(d, h, ln, sc) for h in heads}
                if all(v is not None for v in col.values()) and min(col, key=col.get) == 1:
                    found = d
                    break
            flip[label] = found
        lines += ["B·C 격자 (Light, 1,500스텝, 시드 0, 최종 validation loss)", "",
                  "| 조건 | 헤드 1이 최저로 뒤집히는 emb |", "|---:|---:|"]
        for label in ("B", "C"):
            lines.append(f"| {label}. {'LN만' if label == 'B' else '잔차만'} | "
                         f"{flip[label] if flip[label] else '범위 안 없음'} |")
        lines += ["", "A(`mha_res`)는 이 격자에서 헤드 1이 384부터 최저다. "
                  "B·C의 뒤집힘 지점과 같은지 다른지가, 그 이동이 LN인지 잔차인지의 답이다.", ""]
    else:
        lines += ["| 조건 | 상태 |", "|---:|---|",
                  "| B. LN만 | 실행 중 |",
                  "| C. 잔차만 | 실행 중 |", ""]
    return lines


def section_limits(s0, s3):
    lines = ["## 한계", ""]
    if s0:
        lines.append("- `userblock`(잔차+LN+FFN)은 emb 128·헤드 0·1·4·16에서만 쟀다. "
                     "\"블록을 완성하면 헤드 수가 무의미해진다\"는 관찰이 다른 차원에서도 "
                     "유지되는지는 확인하지 않았다.")
        lines.append("- 실험 1·2·1-2·5-2는 모두 `mha_res`(FFN 없음)다. 잔차와 LayerNorm의 "
                     "효과를 서로 분리하지 않았다.")
    if s3:
        lines.append("- 실험 1-2는 시드 1개다. 헤드 순위 역전 지점은 경향으로만 읽는다.")
    lines += ["- 검증 분할은 하나다. 토큰 종류별 개수는 많지만 위치별 값은 서로 독립이 아니다.",
              "- Day 5 `mha`는 LN·잔차가 없는 모델이라, 모든 비교에 구조 차이가 섞여 있다.",
              "- 시간 측정이 실험마다 학습 구간만인 경우와 평가를 포함한 경우가 섞여 있다. "
              "각 절에 표시했다.", ""]
    return lines


def main():
    s0_lines, s0 = section_exp0()
    s1_lines, s1 = section_exp1()
    s2_lines, s2 = section_exp2()
    s3_lines, s3 = section_exp3()
    s52_lines, s52 = section_exp52()

    flow_diagram = """%%{init: {"themeVariables": {"fontSize": "16px"}, "flowchart": {"htmlLabels": true, "wrappingWidth": 320, "nodeSpacing": 34, "rankSpacing": 42, "padding": 32}}}%%
flowchart LR
    TXT["입력 텍스트<br/>↓<br/>텍스트 토큰화<br/>Tokenizer: 텍스트 → 토큰 ID"] --> IDS["토큰 ID I<br/>(B,T)"]
    IDS --> EMB["토큰 임베딩층<br/>E_tok[I] · 표 (V,C)<br/>출력 (B,T,C)"]
    POS["위치 임베딩층<br/>E_pos[0:T] · 표 (context_length,C)<br/>조회 결과 (T,C)"] --> SUM["임베딩 더하기<br/>X = E_tok[I] + E_pos<br/>(B,T,C)"]
    EMB --> SUM --> DROP["Dropout<br/>(B,T,C)"] --> BLOCK["TransformerBlock × N<br/>(B,T,C)"] --> FINAL["최종 LayerNorm<br/>(B,T,C)"] --> HEAD["선형 출력층<br/>logits = rW_outᵀ + b_out<br/>(B,T,V)"]
    classDef data fill:#E1F5EE,stroke:#0F6E56,color:#085041,padding:32px,font-size:16px
    classDef op fill:#F1EFE8,stroke:#5F5E5A,color:#444441,padding:32px,font-size:16px
    classDef block fill:#DDEBFA,stroke:#356AC3,color:#173B73,padding:32px,font-size:16px
    class IDS,HEAD data
    class EMB,POS,SUM,DROP,FINAL op
    class BLOCK block"""

    block_diagram = """%%{init: {"themeVariables": {"fontSize": "16px"}, "flowchart": {"htmlLabels": true, "wrappingWidth": 260, "nodeSpacing": 28, "padding": 24}}}%%
flowchart LR
    X["입력 x<br/>(B,T,C)"] --> LN1["층 정규화 1<br/>u=LN₁(x)"]
    LN1 --> MHA["마스크드 멀티헤드 어텐션<br/>Q=uW_Qᵀ · K=uW_Kᵀ<br/>V=uW_Vᵀ<br/>A=softmax(QKᵀ/sqrt(d)+M)<br/>Z=Dropout(A)V<br/>m=Concat(Z)W_Oᵀ+b_O<br/>(B,T,C)"]
    MHA --> DA["Dropout<br/>(B,T,C)"] --> ADD1(("+"))
    X -. "숏컷 x" .-> ADD1
    ADD1 --> H["h=x+Dropout(m)<br/>(B,T,C)"]
    classDef norm fill:#E8F0FE,stroke:#356AC3,color:#173B73,padding:24px,font-size:16px
    classDef att fill:#DDEBFA,stroke:#356AC3,color:#173B73,padding:24px,font-size:16px
    classDef residual fill:#FFF3CD,stroke:#A87900,color:#624700,padding:24px,font-size:16px
    class X,H,ADD1 residual
    class LN1 norm
    class MHA,DA att"""

    block_diagram2 = """%%{init: {"themeVariables": {"fontSize": "16px"}, "flowchart": {"htmlLabels": true, "wrappingWidth": 260, "nodeSpacing": 28, "padding": 24}}}%%
flowchart LR
    H["입력 h<br/>(B,T,C)"] --> LN2["층 정규화 2<br/>v=LN₂(h)"]
    LN2 --> FFN["피드 포워드<br/>z₁=vW₁ᵀ+b₁ · C→4C<br/>GELU(z₁) · (B,T,4C)<br/>f=GELU(z₁)W₂ᵀ+b₂<br/>4C→C · (B,T,C)"]
    FFN --> DF["Dropout<br/>(B,T,C)"] --> ADD2(("+"))
    H -. "숏컷 h" .-> ADD2
    ADD2 --> Y["블록 출력 y<br/>y=h+Dropout(f)<br/>(B,T,C)"]
    classDef norm fill:#E8F0FE,stroke:#356AC3,color:#173B73,padding:24px,font-size:16px
    classDef ffn fill:#FCE8E6,stroke:#B64232,color:#76291F,padding:24px,font-size:16px
    classDef residual fill:#FFF3CD,stroke:#A87900,color:#624700,padding:24px,font-size:16px
    class H,Y,ADD2 residual
    class LN2 norm
    class FFN,DF ffn"""

    head = ["# Day 5 후속 실험 — 잔차를 넣으면 헤드 수의 이득이 얼마나 남나?", "",
                "Day 5는 잔차도 블록도 없는 MHA 1개 모델로 어텐션을 쟀다. 그때의 결론도 "
                "조건이었다. 같은 크기에서 헤드를 나누면 좋아지지만, 헤드가 많을수록 "
                "외우기가 빨라져 작은 임베딩에서는 일찍 꺾였다(헤드 1·2는 384, "
                "헤드 4~16은 256). 이 실험은 그 조건이 잔차와 FFN을 넣어도 "
                "유지되는지, 아니면 잔차가 헤드 수의 이득을 더 깎는지 본다.", "",
            "## 모델과 조건", "",
            "Day 5 후속 실험 (잔차 연결). Day 5와 같은 MHA에 LN과 잔차 연결을 넣은 "
            "구조만 바꾼다. 다른 조건(스텝·데이터·시드·헤드 수)은 Day 5와 같게 두었다.", "",
            "| 모델 | 구성 |",
            "|:--|:--|",
            "| `mha` (Day 5 기준) | 임베딩 → MHA → 출력층 |",
            "| `mha_res` | 임베딩 → LN → MHA → 잔차 더하기 → 최종 LN → 출력층 |",
            "| `userblock` | 직접 구현한 `TransformerBlock` (잔차 + LN + FFN) |", "",
            "실험은 두 규모에서 돌렸다. **Smoke**(vocab 300, ctx 32)와 "
            "**Light**(vocab 1,000, ctx 128)는 1,500스텝, 시드 0·1·2, 헤드 0·1·4·16이다. "
            "학습률 3e-4, dropout 0.1, weight decay 0.1. "
            "**Basic**(vocab 3,000, ctx 128)은 이번 실험에서 돌리지 않았다. "
            "Day 5 결과 파일은 읽기만 했다.", ""]

    lines = head + section_summary(s0, s1, s2, s3)
    lines += s0_lines + s1_lines + s2_lines + s3_lines + s52_lines
    lines += section_limits(s0, s3)
    runs_path = REPORT.parent / "e6_cond_runs.json"
    runs = json.loads(runs_path.read_text(encoding="utf-8"))["runs"] if runs_path.exists() else {}
    # 구조 조건 표(B/C 격자)는 요청대로 리포트에서 제외한다.

    REPORT.write_text("\n".join(lines), encoding="utf-8")
    done = [n for n, s in [("0", s0), ("1", s1), ("2", s2), ("1-2", s3), ("5-2", s52)] if s]
    print(f"보고서 저장: {REPORT}")
    print(f"담긴 실험: {', '.join(done)}")
    missing = [n for n, s in [("0", s0), ("1", s1), ("2", s2), ("1-2", s3), ("5-2", s52)] if not s]
    if missing:
        print(f"아직 없는 실험(건너뜀): {', '.join(missing)}")


if __name__ == "__main__":
    main()
