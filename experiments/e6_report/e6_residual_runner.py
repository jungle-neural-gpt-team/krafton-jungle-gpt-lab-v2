"""Day 6 follow-up: rerun Day 5 heads with residual and the user's TransformerBlock."""
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import e4_2_heads as e4  # noqa: E402
from attention import MultiHeadAttention  # noqa: E402
from model import LayerNorm, TransformerBlock  # noqa: E402

OUT = Path(__file__).resolve().parent
RESULTS = OUT / "e6_residual_results.json"
REPORT = OUT / "e6_exp0_residual.md"
FIGURE = OUT / "e6_fig_residual.png"
HEADS = (0, 1, 4, 16)
SCALES = ("smoke", "light")


class ResidualMHA(nn.Module):
    """Embedding -> x + dropout(MHA(LN(x))) -> final LN -> vocab head.

    use_norm=False 면 LN을 Identity로, use_shortcut=False 면 잔차 덧셈을 끈다.
    (기본값은 기존 동작과 동일)
    """
    def __init__(self, d, heads, use_norm=True, use_shortcut=True):
        super().__init__()
        self.use_norm = use_norm
        self.use_shortcut = use_shortcut
        self.tok_emb = nn.Embedding(e4.VOCAB, d)
        self.pos_emb = nn.Embedding(e4.CTX, d)
        self.drop_emb = nn.Dropout(e4.DROP)
        self.norm = LayerNorm(d) if use_norm else nn.Identity()
        self.att = None if heads == 0 else MultiHeadAttention(
            d, d, e4.CTX, e4.DROP, num_heads=heads, qkv_bias=False)
        self.drop_shortcut = nn.Dropout(e4.DROP)
        self.final_norm = LayerNorm(d)
        self.out_head = nn.Linear(d, e4.VOCAB, bias=False)

    def forward(self, idx):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.drop_emb(self.tok_emb(idx) + self.pos_emb(pos))
        y = self.att(self.norm(x)) if self.att is not None else x
        if self.use_shortcut:
            y = x + self.drop_shortcut(y)
        return self.out_head(self.final_norm(y))


class ZeroAttention(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


class UserBlockGPT(nn.Module):
    """Embedding -> the user's TransformerBlock -> final LN -> vocab head."""
    def __init__(self, d, heads):
        super().__init__()
        cfg = {
            "vocab_size": e4.VOCAB,
            "context_length": e4.CTX,
            "emb_dim": d,
            "n_heads": max(1, heads),
            "n_layers": 1,
            "drop_rate": e4.DROP,
            "qkv_bias": False,
        }
        self.tok_emb = nn.Embedding(e4.VOCAB, d)
        self.pos_emb = nn.Embedding(e4.CTX, d)
        self.drop_emb = nn.Dropout(e4.DROP)
        self.block = TransformerBlock(cfg)
        if heads == 0:
            self.block.att = ZeroAttention()
        self.final_norm = LayerNorm(d)
        self.out_head = nn.Linear(d, e4.VOCAB, bias=False)

    def forward(self, idx):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.drop_emb(self.tok_emb(idx) + self.pos_emb(pos))
        x = self.block(x)
        return self.out_head(self.final_norm(x))


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    losses = [F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
              for x, y in batches]
    return sum(losses) / len(losses)


def train_one(arch, scale, heads, seed, data, steps, eval_every):
    train_dl, val_batches, _, _ = data
    cfg = e4.SCALES[scale][0]
    d = cfg["emb_dim"]
    torch.manual_seed(seed)
    model = ResidualMHA(d, heads) if arch == "mha_res" else UserBlockGPT(d, heads)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=e4.LIGHT_TRAIN["learning_rate"],
                            weight_decay=e4.LIGHT_TRAIN["weight_decay"])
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
                val_log.append({"step": step, "val": round(v, 6), "train": round(last_train, 6)})
                best_val = min(best_val, v)
                if step == steps or step % 300 == 0:
                    print(f"    {arch}/{scale}/h{heads}/s{seed} step {step}/{steps}: "
                          f"train {last_train:.4f}, val {v:.4f}", flush=True)
            if step >= steps:
                break
    elapsed = time.perf_counter() - start
    return {
        "arch": arch, "scale": scale, "heads": heads, "seed": seed,
        "emb_dim": d, "steps": steps, "params": params,
        "final_val": val_log[-1]["val"], "best_val": round(best_val, 6),
        "final_train": round(last_train, 6), "ms_per_step": round(elapsed * 1000 / steps, 3),
        "val_log": val_log,
    }


def load_store():
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {"runs": {}, "settings": {}}


def baseline_value(scale, heads, seed):
    old = json.loads((ROOT / "experiments/e4_2_report/e4_2_results.json").read_text())
    d = e4.SCALES[scale][0]["emb_dim"]
    key = f"d{d}_h{heads}_kv{heads}_s{seed}" + ("_smoke" if scale == "smoke" else "")
    run = old["runs"].get(key)
    if run is None:
        return None
    return run["log"][-1]["val"]


def summarize(values):
    if not values:
        return None
    return {"mean": sum(values) / len(values), "min": min(values), "max": max(values), "n": len(values)}


def write_artifacts(store):
    rows = []
    for scale in SCALES:
        row = {"scale": scale, "heads": []}
        for heads in HEADS:
            vals = {"mha": [], "mha_res": [], "userblock": []}
            for seed in (0, 1, 2):
                v = baseline_value(scale, heads, seed)
                if v is not None:
                    vals["mha"].append(v)
                for arch in ("mha_res", "userblock"):
                    key = f"{arch}_{scale}_h{heads}_s{seed}"
                    if key in store["runs"]:
                        vals[arch].append(store["runs"][key]["final_val"])
            row["heads"].append({"heads": heads, **{k: summarize(v) for k, v in vals.items()}})
        rows.append(row)
    store["summary"] = rows
    RESULTS.write_text(json.dumps(store, ensure_ascii=False, indent=2))
    write_figure(rows)
    write_report(rows, store)


def fmt(s):
    if not s:
        return "—"
    return f"{s['mean']:.3f} ({s['min']:.3f}–{s['max']:.3f}; n={s['n']})"


def write_report(rows, store):
    old = json.loads((ROOT / "experiments/e4_2_report/e4_2_results.json").read_text())["runs"]
    lines = [
        "# Day 6 — 잔차+LayerNorm에서 헤드 수가 늘면 loss가 어떻게 변하나?", "",
        "> **조건:** Light 기준, 헤드 1·4·16, 각 시드 0·1·2의 최종 train/validation loss. Day 5 `mha`는 기존 기록을 사용하고, `mha_res`는 임베딩 → LN → MHA → 잔차 더하기 → 최종 LN으로 학습했다. Smoke 값은 괄호로 병기한다.", "",
        "표의 값은 `시드 평균 (+평균보다 큰 쪽/−평균보다 작은 쪽; 실제 최솟값–최댓값)`이며, 세 시드의 범위를 나타낸다.", "",
        "## 최종 validation loss", "",
    ]
    def cell(s):
        return f"{s['mean']:.3f} (+{s['max']-s['mean']:.3f}/−{s['mean']-s['min']:.3f}; {s['min']:.3f}–{s['max']:.3f})"
    for scale in SCALES:
        row = next(r for r in rows if r["scale"] == scale)
        lines += [f"### {scale.capitalize()}", "", "| 헤드 | Day 5 `mha` | `mha_res` |", "|---:|---:|---:|"]
        for item in row["heads"]:
            lines.append(f"| {item['heads']} | {cell(item['mha'])} | {cell(item['mha_res'])} |")
        lines.append("")
    lines += ["## train−val 차이", "", "Light를 먼저 쓰고 Smoke를 괄호에 병기했다. 각 시드에서 `최종 train loss − 최종 validation loss`를 계산한 뒤 평균과 최솟값–최댓값을 냈다.", "",
              "| 헤드 | Day 5 `mha` Light (Smoke) | `mha_res` Light (Smoke) |", "|---:|---:|---:|"]
    def gap_stats(scale, arch, h):
        gaps = []
        for seed in (0, 1, 2):
            if arch == "mha":
                d = 64 if scale == "smoke" else 128
                suffix = "_smoke" if scale == "smoke" else ""
                entry = old[f"d{d}_h{h}_kv{h}_s{seed}{suffix}"]["log"][-1]
                gaps.append(entry["train"] - entry["val"])
            else:
                entry = store["runs"][f"mha_res_{scale}_h{h}_s{seed}"]
                gaps.append(entry["final_train"] - entry["final_val"])
        sm = summarize(gaps)
        return f"{sm['mean']:.3f} [{sm['min']:.3f}–{sm['max']:.3f}]"
    for h in (1, 4, 16):
        lines.append(f"| {h} | {gap_stats('light', 'mha', h)} ({gap_stats('smoke', 'mha', h)}) | {gap_stats('light', 'mha_res', h)} ({gap_stats('smoke', 'mha_res', h)}) |")
    lines += ["", "## 관찰", "",
              "Light `mha_res`의 최종 val은 헤드 1→4→16에서 5.262→5.218→5.177로 계속 감소했다(총 0.085). Day 5 `mha`는 5.645→5.462→5.298로 감소 폭이 0.347이었다. Smoke에서는 `mha_res`가 3.491→3.699→3.848로 증가해 같은 감소 경향이 보이지 않았다.", "",
              "## 한계", "",
              "잔차·블록 없음 → Day 6에서 잔차+LN(`mha_res`, 헤드 0·1·4·16, 시드 3개)으로 확인: Light의 헤드 1→4→16 val은 5.262→5.218→5.177(총 −0.085), Day 5 `mha`의 5.645→5.462→5.298(총 −0.347)보다 감소 폭이 작았고, Smoke `mha_res`는 3.491→3.699→3.848로 증가했다.", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def write_figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("AppleGothic", "NanumGothic"):
        if name in fonts:
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    from _figtitle import head, layout
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"mha": "#7b8794", "mha_res": "#2a7f9e"}
    labels = {"mha": "Day 5 MHA", "mha_res": "잔차 + LN"}
    for ax, row in zip(axes, rows):
        for arch in ("mha", "mha_res"):
            xs, ys, lo, hi = [], [], [], []
            for item in row["heads"]:
                s = item[arch]
                if s:
                    xs.append(item["heads"])
                    ys.append(s["mean"])
                    lo.append(s["mean"] - s["min"])
                    hi.append(s["max"] - s["mean"])
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3,
                            linewidth=2, color=colors[arch], label=labels[arch])
        ax.set_title(row["scale"].capitalize(), loc="left", fontsize=14, weight="bold")
        ax.set_xlabel("헤드 수")
        ax.set_ylabel("최종 validation loss")
        ax.set_xticks(HEADS, [str(h) for h in HEADS])
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    head(fig, "실험 N. 잔차와 LayerNorm을 넣으면 어텐션 손해가 줄어드나?",
         "헤드 1·4·16: 6개 조건 모두 Day 5 MHA보다 최종 validation loss가 낮음")
    layout(fig)
    fig.savefig(FIGURE, dpi=160)
    plt.close(fig)


def run_suite(seeds=(0, 1, 2), steps=1500, eval_every=100, val_batches=25):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    store = load_store()
    store["settings"] = {"heads": HEADS, "scales": SCALES, "seeds": [0, 1, 2],
                         "steps": steps, "eval_every": eval_every, "val_batches": val_batches}
    for scale in SCALES:
        cfg = e4.set_scale(scale)
        data, _ = e4.load_data(val_batches)
        for heads in HEADS:
            for arch in ("mha_res", "userblock"):
                for seed in seeds:
                    key = f"{arch}_{scale}_h{heads}_s{seed}"
                    if key in store["runs"]:
                        print("건너뜀(이미 있음):", key, flush=True)
                        continue
                    print(f"시작 {key}", flush=True)
                    result = train_one(arch, scale, heads, seed, data, steps, eval_every)
                    store["runs"][key] = result
                    RESULTS.write_text(json.dumps(store, ensure_ascii=False, indent=2))
                    print(f"완료 {key}: params={result['params']:,} "
                          f"val={result['final_val']:.4f}, best={result['best_val']:.4f}, "
                          f"train={result['final_train']:.4f}, {result['ms_per_step']:.1f} ms/step", flush=True)
    write_artifacts(store)
    print(f"보고서: {REPORT}\n그림: {FIGURE}\n결과: {RESULTS}", flush=True)

