"""Day 6: reproduce selected Day 5 plots with residual + pre-LN MHA."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
import e4_2_heads as E  # noqa: E402
from e6_residual_runner import ResidualMHA  # noqa: E402

OUT = Path(__file__).resolve().parent
DAY5 = ROOT / "experiments/e4_2_report/e4_2_results.json"
STEPS, EVAL_EVERY, VAL_BATCHES = 1500, 100, 25


def load_day5():
    return json.loads(DAY5.read_text())["runs"]


def baseline_key(d, heads, seed):
    return f"d{d}_h{heads}_kv{heads}_s{seed}"


def baseline(d, heads, seed):
    return load_day5()[baseline_key(d, heads, seed)]


def train_residual(d, heads, seed, data):
    train_dl, val_batches, _, _ = data
    torch.manual_seed(seed)
    model = ResidualMHA(d, heads)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(
        model.parameters(), lr=E.LIGHT_TRAIN["learning_rate"],
        weight_decay=E.LIGHT_TRAIN["weight_decay"])
    best_val, train_sum, train_n, last_train = math.inf, 0.0, 0, math.nan
    log, step, train_seconds = [], 0, 0.0
    while step < STEPS:
        for x, y in train_dl:
            model.train()
            t0 = time.perf_counter()
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), E.LIGHT_TRAIN["grad_clip"])
            opt.step()
            train_seconds += time.perf_counter() - t0
            step += 1
            train_sum += loss.item()
            train_n += 1
            if step % EVAL_EVERY == 0 or step == 1 or step == STEPS:
                last_train = train_sum / train_n
                train_sum, train_n = 0.0, 0
                model.eval()
                with torch.no_grad():
                    val = sum(F.cross_entropy(model(vx).flatten(0, 1), vy.flatten()).item()
                              for vx, vy in val_batches) / len(val_batches)
                best_val = min(best_val, val)
                log.append({"step": step, "train": round(last_train, 6), "val": round(val, 6)})
                if step == STEPS or step % 300 == 0:
                    print(f"    mha_res d{d} h{heads} s{seed} {step}/{STEPS}: "
                          f"train={last_train:.4f} val={val:.4f}", flush=True)
            if step >= STEPS:
                break
    return {"arch": "mha_res", "d": d, "heads": heads, "kv_heads": heads,
            "seed": seed, "steps": STEPS, "params": params,
            "sec_per_step": train_seconds / STEPS, "final_train": last_train,
            "final_val": log[-1]["val"], "best_val": best_val, "log": log}


def load_results(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else {"runs": {}, "settings": {}}


def save_results(name, result):
    (OUT / name).write_text(json.dumps(result, ensure_ascii=False, indent=2))


def run_grid(name, configs, seeds, data):
    result = load_results(name)
    total = len(configs) * len(seeds)
    done = 0
    for d, h in configs:
        for seed in seeds:
            key = f"d{d}_h{h}_s{seed}"
            if key in result["runs"]:
                print("이미 완료, 건너뜀:", key, flush=True)
                done += 1
                continue
            print(f"시작 {key} ({done+1}/{total})", flush=True)
            run = train_residual(d, h, seed, data)
            result["runs"][key] = run
            save_results(name, result)
            done += 1
            print(f"완료 {key}: val={run['final_val']:.4f}, "
                  f"{run['sec_per_step']*1000:.1f} ms/step", flush=True)
    result["settings"] = {"scale": "light", "steps": STEPS, "eval_every": EVAL_EVERY,
                          "val_batches": VAL_BATCHES, "seeds": list(seeds)}
    save_results(name, result)
    return result


def stats(values):
    return sum(values) / len(values), min(values), max(values)


def series_for(name, d, h, seeds=(0, 1, 2)):
    res = load_results(name)["runs"]
    day5 = [baseline(d, h, s) for s in seeds]
    new = [res[f"d{d}_h{h}_s{s}"] for s in seeds]
    return day5, new


def configure_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("AppleGothic", "NanumGothic", "DejaVu Sans"):
        if name in fonts:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "font.size": 10})
    return plt


def plot_band(ax, xs, vals, color, label):
    means, lows, highs = zip(*[stats(v) for v in vals])
    ax.plot(xs, means, color=color, marker="o", lw=2, label=label)
    ax.fill_between(xs, lows, highs, color=color, alpha=0.15, lw=0)
    for x, ys in zip(xs, vals):
        ax.scatter([x] * len(ys), ys, color=color, alpha=0.45, s=14, zorder=3)


def plot_exp2(name):
    import matplotlib.pyplot as plt
    from _figtitle import head, layout
    plt = configure_plot()
    hs = [0, 1, 4, 16, 32, 64]
    new_runs = load_results(name)["runs"]
    prior_runs = json.loads((OUT / "e6_residual_results.json").read_text())["runs"]
    base, new, base_ms, new_ms = [], [], [], []
    for h in hs:
        old = [baseline(128, h, seed) for seed in (0, 1, 2)]
        if h in (32, 64):
            fresh = [new_runs[f"d128_h{h}_s{seed}"] for seed in (0, 1, 2)]
        else:
            fresh = [prior_runs[f"mha_res_light_h{h}_s{seed}"] for seed in (0, 1, 2)]
        base.append([r["log"][-1]["val"] for r in old])
        new.append([r["final_val"] for r in fresh])
        base_ms.append([r["sec_per_step"] * 1000 for r in old])
        new_ms.append([(r["sec_per_step"] if "sec_per_step" in r else r["ms_per_step"] / 1000) * 1000
                       for r in fresh])
    xs = list(range(len(hs)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for values, color, label in ((base, "#2a6fdb", "Day 5 mha"), (new, "#e8590c", "Day 6 mha_res")):
        plot_band(axes[0], xs, values, color, label)
    axes[0].set_xticks(xs, [f"{h}\n(d={128//h if h else 0})" for h in hs])
    axes[0].set(xlabel="헤드 수 (head_dim)", ylabel="최종 validation loss", title="헤드 수에 따른 최종 loss")
    axes[0].legend(fontsize=8)
    for values, color, label in ((base_ms, "#2a6fdb", "Day 5 mha"), (new_ms, "#e8590c", "Day 6 mha_res")):
        plot_band(axes[1], xs, values, color, label)
    axes[1].set_xticks(xs, [f"{h}\n(d={128//h if h else 0})" for h in hs])
    axes[1].set(xlabel="헤드 수 (head_dim)", ylabel="ms / step", title="기록된 학습 시간")
    axes[1].legend(fontsize=8)
    idx1 = hs.index(1)
    bdrop = stats(base[idx1])[0] - stats(base[-1])[0]
    rdrop = stats(new[idx1])[0] - stats(new[-1])[0]
    head(fig, "실험 2. emb 128에서 헤드를 늘리면 mha_res도 좋아지나?",
         f"헤드 1→64 최종 val 감소: Day 5 mha {bdrop:.2f}, mha_res {rdrop:.2f}. (Light, 시드 3개)")
    layout(fig)
    path = OUT / "e6_fig2_heads.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("그림 저장:", path)


def write_exp2_report(name):
    new_runs = load_results(name)["runs"]
    prior_runs = json.loads((OUT / "e6_residual_results.json").read_text())["runs"]
    lines = ["# Day 6 실험 2 — 헤드 32·64 추가", "",
             "> **조건:** Light, emb 128, 1,500스텝, 시드 0·1·2. `mha`는 Day 5 기존 결과, `mha_res`는 잔차+사전 LayerNorm 결과다. 헤드 0·1·4·16의 `mha_res`는 앞선 Day 6 실행값을 재사용하고, 32·64를 이번에 추가 학습했다.", "",
             "값은 시드 평균 [최솟값–최댓값]이다.", "",
             "| 헤드 | Day 5 `mha` 최종 val | `mha_res` 최종 val |", "|---:|---:|---:|"]
    for h in (0, 1, 4, 16, 32, 64):
        old_vals, new_vals = [], []
        for seed in (0, 1, 2):
            old_vals.append(baseline(128, h, seed)["log"][-1]["val"])
            if h in (32, 64):
                new_vals.append(new_runs[f"d128_h{h}_s{seed}"]["final_val"])
            else:
                new_vals.append(prior_runs[f"mha_res_light_h{h}_s{seed}"]["final_val"])
        om, omin, omax = stats(old_vals)
        nm, nmin, nmax = stats(new_vals)
        lines.append(f"| {h} | {om:.3f} [{omin:.3f}–{omax:.3f}] | {nm:.3f} [{nmin:.3f}–{nmax:.3f}] |")
    lines += ["", "헤드 1→64에서 최종 val은 Day 5 `mha`가 5.645→5.201(0.444 감소), `mha_res`가 5.262→5.134(0.128 감소)했다.", "",
              "**그림 시간축 주의:** Day 5 시간은 학습 구간만 잰 값이다. 기존 `mha_res` 헤드 0·1·4·16 시간은 평가를 포함한 경과 시간이고, 이번 헤드 32·64 시간은 학습 구간만 잰 값이라 시간선은 완전히 같은 측정법끼리의 비교가 아니다.", ""]
    (OUT / "e6_exp2_heads32_64.md").write_text("\n".join(lines), encoding="utf-8")


def task1():
    E.set_scale("light")
    data, _ = E.load_data(VAL_BATCHES)
    configs = [(128, h) for h in (32, 64)]
    run_grid("e6_exp2_heads32_64.json", configs, (0, 1, 2), data)
    plot_exp2("e6_exp2_heads32_64.json")
    write_exp2_report("e6_exp2_heads32_64.json")


def exp1_series(name, d):
    new = load_results(name)["runs"]
    old = [baseline(d, 4, seed) for seed in (0, 1, 2)]
    fresh = [new[f"d{d}_h4_s{seed}"] for seed in (0, 1, 2)]
    return old, fresh


def plot_exp1(name):
    import matplotlib.pyplot as plt
    from _figtitle import head, layout
    plt = configure_plot()
    dims = [32, 64, 128, 192, 256, 384, 512, 768]
    series = {"mha": {"val": [], "gap": [], "ms": []},
              "mha_res": {"val": [], "gap": [], "ms": []}}
    for d in dims:
        old, fresh = exp1_series(name, d)
        series["mha"]["val"].append([r["log"][-1]["val"] for r in old])
        series["mha"]["gap"].append([r["log"][-1]["val"] - r["log"][-1]["train"] for r in old])
        series["mha"]["ms"].append([r["sec_per_step"] * 1000 for r in old])
        series["mha_res"]["val"].append([r["final_val"] for r in fresh])
        series["mha_res"]["gap"].append([r["final_val"] - r["final_train"] for r in fresh])
        series["mha_res"]["ms"].append([r["sec_per_step"] * 1000 for r in fresh])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    colors = {"mha": "#2a6fdb", "mha_res": "#e8590c"}
    labels = {"mha": "Day 5 mha", "mha_res": "Day 6 mha_res"}
    for arch in ("mha", "mha_res"):
        plot_band(axes[0], dims, series[arch]["val"], colors[arch], labels[arch])
        plot_band(axes[1], dims, series[arch]["gap"], colors[arch], labels[arch])
        plot_band(axes[2], dims, series[arch]["ms"], colors[arch], labels[arch])
    axes[0].set(xlabel="emb_dim (헤드 4 고정)", ylabel="최종 validation loss", title="최종 val loss")
    axes[0].set_xscale("log", base=2); axes[0].set_xticks(dims, [str(d) for d in dims]); axes[0].legend(fontsize=8)
    axes[1].axhline(0, color="#212529", lw=0.8)
    axes[1].set(xlabel="emb_dim", ylabel="최종 val - train", title="일반화 차이")
    axes[1].set_xscale("log", base=2); axes[1].set_xticks(dims, [str(d) for d in dims]); axes[1].legend(fontsize=8)
    axes[2].set(xlabel="emb_dim", ylabel="학습 ms / step", title="학습 비용")
    axes[2].set_xscale("log", base=2); axes[2].set_xticks(dims, [str(d) for d in dims]); axes[2].legend(fontsize=8)
    means_mha = [stats(v)[0] for v in series["mha"]["val"]]
    means_res = [stats(v)[0] for v in series["mha_res"]["val"]]
    dm, dr = dims[means_mha.index(min(means_mha))], dims[means_res.index(min(means_res))]
    head(fig, "실험 1. 임베딩 차원을 늘리면 mha_res도 좋아질까?",
         f"최종 val 최저: Day 5 mha emb {dm} ({min(means_mha):.2f}), mha_res emb {dr} ({min(means_res):.2f}). (헤드 4, Light, 시드 3개)")
    layout(fig)
    path = OUT / "e6_fig1_size.png"
    fig.savefig(path, dpi=130); plt.close(fig)
    print("그림 저장:", path)


def write_exp1_report(name):
    lines = ["# Day 6 실험 1 — 임베딩 차원 비교", "",
             "> **조건:** Light, 헤드 4 고정, emb 32·64·128·192·256·384·512·768, 1,500스텝, 시드 0·1·2. `mha`는 Day 5 기록, `mha_res`는 잔차+사전 LayerNorm 모델이다.", "",
             "값은 시드 평균 [최솟값–최댓값]이다.", "",
             "| emb | Day 5 `mha` 최종 val | `mha_res` 최종 val |", "|---:|---:|---:|"]
    name_data = load_results(name)["runs"]
    for d in (32, 64, 128, 192, 256, 384, 512, 768):
        old = [baseline(d, 4, s)["log"][-1]["val"] for s in (0, 1, 2)]
        new = [name_data[f"d{d}_h4_s{s}"]["final_val"] for s in (0, 1, 2)]
        om, omin, omax = stats(old); nm, nmin, nmax = stats(new)
        lines.append(f"| {d} | {om:.3f} [{omin:.3f}–{omax:.3f}] | {nm:.3f} [{nmin:.3f}–{nmax:.3f}] |")
    lines += ["", "세 지표(최종 val, 최종 val−train, 학습 시간)는 그림에 평균선과 시드 최솟값–최댓값 음영으로 표시했다.", ""]
    (OUT / "e6_exp1_embedding.md").write_text("\n".join(lines), encoding="utf-8")


def task2():
    E.set_scale("light")
    data, _ = E.load_data(VAL_BATCHES)
    dims = (32, 64, 128, 192, 256, 384, 512, 768)
    name = "e6_exp1_embedding.json"
    run_grid(name, [(d, 4) for d in dims], (0, 1, 2), data)
    plot_exp1(name)
    write_exp1_report(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, choices=[1, 2], required=True)
    args = parser.parse_args()
    if args.task == 1:
        task1()
    elif args.task == 2:
        task2()
