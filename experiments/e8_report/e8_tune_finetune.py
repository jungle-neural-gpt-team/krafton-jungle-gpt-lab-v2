# -*- coding: utf-8 -*-
"""
Day 8 감성 분류 미세 튜닝 + Ray Tune 하이퍼파라미터 탐색.

세 단계로 나뉜다. 한 단계씩 따로 실행할 수 있다.

  1) pretrain : backbone 2개를 사전 학습하고 val 최저 지점의 가중치를 저장한다(early stopping).
                  light  = 과제 기본 LIGHT_CONFIG (차원 128 · 블록 2 · 헤드 4)
                  e7best = Day 7에서 고른 조합   (차원 384 · 블록 8 · 헤드 4)
  2) tune     : Ray Tune으로 미세 튜닝 조합을 탐색한다. val 정확도로 고른다.
                  backbone(light/e7best) × 학습 범위(head/last1/all) × loss(ce/bce) × lr
  3) final    : 가장 좋은 조합을 시드 3개로 다시 학습하고 test에서 한 번만 잰다.

사용하는 학생 구현: src/finetune.py의 prepare_for_classification, last_token_logits.
학습 범위 head/all은 prepare_for_classification이 만든 기본 상태(last1)에서
requires_grad만 바꿔 만든다. loss bce는 num_classes=1로 출력 1개를 쓴다.

실행 (저장소 루트에서):
    pip install "ray[tune]" pandas
    python experiments/e8_report/e8_tune_finetune.py pretrain
    python experiments/e8_report/e8_tune_finetune.py tune --cpus-per-trial 2
    python experiments/e8_report/e8_tune_finetune.py final
    python experiments/e8_report/e8_tune_finetune.py plot
빠른 동작 확인:
    python experiments/e8_report/e8_tune_finetune.py pretrain --max-steps 60 --eval-every 20
    python experiments/e8_report/e8_tune_finetune.py tune --quick
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "src"))

from bpe import BPETokenizer  # noqa: E402
from configs import LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN  # noqa: E402
from dataset import create_dataloader_v1  # noqa: E402
from finetune import last_token_logits, load_sentiment_jsonl, prepare_for_classification  # noqa: E402
from model import GPTModel  # noqa: E402
from train import calc_loss_batch as lm_loss_batch  # noqa: E402

BACKBONES = {
    "light": {**LIGHT_CONFIG},
    "e7best": {**LIGHT_CONFIG, "emb_dim": 384, "n_layers": 8, "n_heads": 4},
    # 데이터를 늘렸을 때 최적 크기가 커지는지 보려고 더 넓은 쪽을 하나 둔다.
    # E7 표에서 블록 8 기준 차원 512가 4.740으로 384(4.743)보다 근소하게 낮았다.
    "e7wide": {**LIGHT_CONFIG, "emb_dim": 512, "n_layers": 8, "n_heads": 8},
}
PRETRAIN_JSON = HERE / "e8_pretrain.json"
TUNE_CSV = HERE / "e8_tune_trials.csv"
TUNE_JSON = HERE / "e8_tune_best.json"
FINAL_JSON = HERE / "e8_final.json"


def ckpt_path(name):
    return DATA / f"e8_backbone_{name}.pth"   # *.pth 는 .gitignore 대상


def set_all_seeds(seed):
    import random
    random.seed(seed)
    torch.manual_seed(seed)


def load_tokenizer(fast=False):
    """fast=True면 FastBPETokenizer를 쓴다. 결과는 같고 encode만 빠르다.
    긴 텍스트를 한 번에 encode하는 사전 학습에서 차이가 크다 (10만 자 기준 약 20배)."""
    cls = BPETokenizer
    if fast:
        try:
            from bpe_fast import FastBPETokenizer
            cls = FastBPETokenizer
        except ImportError as e:
            print(f"bpe_fast 사용 안 함: {e}", flush=True)
    return cls(vocab_size=LIGHT_DATA["vocab_size"]).load(str(ROOT / LIGHT_DATA["vocab_path"]))


# --------------------------------------------------------------------------
# 1) 사전 학습 (early stopping)
# --------------------------------------------------------------------------

@torch.no_grad()
def lm_eval(model, loader, device, max_batches=None):
    model.eval()
    tot, n = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        tot += lm_loss_batch(x, y, model, device).item()
        n += 1
    model.train()
    return tot / max(n, 1)


def cmd_pretrain(a):
    device = torch.device(a.device)
    # 사전 학습은 긴 텍스트를 한 번에 encode하므로 기본으로 빠른 토크나이저를 쓴다.
    tok = load_tokenizer(fast=not a.slow_bpe)
    if a.lm_chars is None:
        n_chars = LIGHT_DATA["chars"]        # 기본 10만 자
    elif a.lm_chars <= 0:
        n_chars = None                        # 전체 (슬라이스에 None을 주면 끝까지)
    else:
        n_chars = a.lm_chars
    corpus = (DATA / "nsmc_lm_train.txt").read_text(encoding="utf-8")[:n_chars]
    val_corpus = (DATA / "nsmc_lm_val.txt").read_text(encoding="utf-8")[
        :(n_chars // 5) if n_chars else None]
    print(f"사전 학습 글자 수: train {len(corpus):,} / val {len(val_corpus):,}", flush=True)
    ctx = LIGHT_CONFIG["context_length"]
    tr = create_dataloader_v1(corpus, tok, batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx,
                              stride=ctx, drop_last=True, shuffle=True)
    va = create_dataloader_v1(val_corpus, tok, batch_size=LIGHT_TRAIN["batch_size"], max_length=ctx,
                              stride=ctx, drop_last=False, shuffle=False)
    print(f"train {len(tr)} batches/epoch, val {len(va)} batches, device={device}", flush=True)

    store = json.loads(PRETRAIN_JSON.read_text()) if PRETRAIN_JSON.exists() else {}
    import wandb

    for name in a.backbones:
        cfg = BACKBONES[name]
        set_all_seeds(0)
        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "e8_pretrain"),
            entity=os.environ.get("WANDB_ENTITY"),
            name=name,
            config={
                "backbone": name,
                "max_steps": a.max_steps,
                "eval_every": a.eval_every,
                "patience": a.patience,
                "context_length": ctx,
                "batch_size": LIGHT_TRAIN["batch_size"],
                "learning_rate": LIGHT_TRAIN["learning_rate"],
                "weight_decay": LIGHT_TRAIN["weight_decay"],
                "emb_dim": cfg["emb_dim"],
                "n_layers": cfg["n_layers"],
                "n_heads": cfg["n_heads"],
            },
            reinit=True,
        )
        model = GPTModel(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LIGHT_TRAIN["learning_rate"],
                                weight_decay=LIGHT_TRAIN["weight_decay"])
        best, best_step, bad, step, log = math.inf, 0, 0, 0, []
        t0 = time.perf_counter()
        done = False
        while not done:
            for x, y in tr:
                loss = lm_loss_batch(x, y, model, device)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), LIGHT_TRAIN["grad_clip"])
                opt.step()
                step += 1
                if step % a.eval_every == 0:
                    v = lm_eval(model, va, device)
                    log.append({"step": step, "val": round(v, 5), "train": round(loss.item(), 5)})
                    if v < best - 1e-4:
                        best, best_step, bad = v, step, 0
                        torch.save({"model_state_dict": model.state_dict(), "config": cfg}, ckpt_path(name))
                    else:
                        bad += 1
                    elapsed = time.perf_counter() - t0
                    rate = step / max(elapsed, 1e-9)
                    eta = max(0, (a.max_steps - step) / max(rate, 1e-9))
                    wandb.log({
                        "train/loss": loss.item(),
                        "val/loss": v,
                        "val/best": best,
                        "time/elapsed_s": elapsed,
                        "time/step_per_s": rate,
                        "time/eta_s": eta,
                    }, step=step)
                    print(f"  [{name}] step {step}: train {loss.item():.4f} val {v:.4f} "
                          f"(best {best:.4f} @ {best_step})", flush=True)
                    if bad >= a.patience or step >= a.max_steps:
                        done = True
                        break
                if step >= a.max_steps:
                    done = True
                    break
        params = sum(p.numel() for p in model.parameters())
        store[name] = {"config": cfg, "params": params, "best_val": round(best, 5),
                       "best_step": best_step, "stopped_step": step,
                       "sec": round(time.perf_counter() - t0, 1), "log": log}
        PRETRAIN_JSON.write_text(json.dumps(store, ensure_ascii=False, indent=1))
        wandb.summary["best_val"] = best
        wandb.summary["best_step"] = best_step
        wandb.summary["stopped_step"] = step
        wandb.summary["sec"] = round(time.perf_counter() - t0, 1)
        wandb.finish()
        print(f"== {name}: best val {best:.4f} @ step {best_step} → {ckpt_path(name).name}", flush=True)


# --------------------------------------------------------------------------
# 2) 분류 데이터: 한 번만 encode 하고, 배치마다 가장 긴 리뷰 길이까지만 pad
# --------------------------------------------------------------------------

def encode_rows(rows, tok, max_len):
    return [(tok.encode(r["text"])[:max_len] or [tok.get_pad_id()], r["label"]) for r in rows]


def batches(encoded, batch_size, pad_id, shuffle, seed):
    """배치 안에서 가장 긴 리뷰까지만 오른쪽 pad. last_token_logits가 pad 길이와 무관하므로 결과는 같다."""
    idx = list(range(len(encoded)))
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(encoded), generator=g).tolist()
    for s in range(0, len(idx), batch_size):
        chunk = [encoded[i] for i in idx[s:s + batch_size]]
        if shuffle and len(chunk) < batch_size:
            break                                   # drop_last
        L = max(len(ids) for ids, _ in chunk)
        x = torch.tensor([ids + [pad_id] * (L - len(ids)) for ids, _ in chunk], dtype=torch.long)
        y = torch.tensor([lab for _, lab in chunk], dtype=torch.long)
        yield x, y


def build_classifier(backbone, unfreeze, loss_kind, device):
    cfg = BACKBONES[backbone]
    model = GPTModel(cfg)
    state = torch.load(ckpt_path(backbone), map_location="cpu", weights_only=True)["model_state_dict"]
    model.load_state_dict(state)
    model = prepare_for_classification(model, num_classes=1 if loss_kind == "bce" else 2)  # 학생 구현
    if unfreeze == "head":          # 출력층만
        for p in list(model.trf_blocks[-1].parameters()) + list(model.final_norm.parameters()):
            p.requires_grad = False
    elif unfreeze == "all":         # 전체
        for p in model.parameters():
            p.requires_grad = True
    # "last1"은 prepare_for_classification 그대로 (마지막 블록 + final_norm + 출력층)
    return model.to(device)


def loss_and_correct(logits, y, loss_kind):
    if loss_kind == "bce":
        z = logits.squeeze(-1)                                         # (B,)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y.float())
        pred = (z > 0).long()
    else:
        loss = torch.nn.functional.cross_entropy(logits, y)
        pred = logits.argmax(dim=-1)
    return loss, (pred == y).sum().item()


@torch.no_grad()
def cls_eval(model, encoded, pad_id, loss_kind, device, batch_size=128):
    model.eval()
    tot, correct, n = 0.0, 0, 0
    for x, y in batches(encoded, batch_size, pad_id, shuffle=False, seed=0):
        x, y = x.to(device), y.to(device)
        logits = last_token_logits(model, x, pad_id)                     # 학생 구현
        loss, c = loss_and_correct(logits, y, loss_kind)
        tot += loss.item() * len(y)
        correct += c
        n += len(y)
    model.train()
    return tot / n, correct / n


def train_classifier(config, train_enc, val_enc, pad_id, device, report=None, seed=0):
    set_all_seeds(seed)
    model = build_classifier(config["backbone"], config["unfreeze"], config["loss"], device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=config["lr"], weight_decay=config["weight_decay"])
    hist = []
    for epoch in range(1, config["epochs"] + 1):
        t0 = time.perf_counter()
        model.train()
        for x, y in batches(train_enc, config["batch_size"], pad_id, shuffle=True, seed=seed * 100 + epoch):
            x, y = x.to(device), y.to(device)
            loss, _ = loss_and_correct(last_token_logits(model, x, pad_id), y, config["loss"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        val_loss, val_acc = cls_eval(model, val_enc, pad_id, config["loss"], device)
        # train 지표도 같은 cls_eval로 잰다. 전체 6000개는 느려서 val과 같은 개수만 본다.
        train_loss, train_acc = cls_eval(model, train_enc[:len(val_enc)], pad_id, config["loss"], device)
        row = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
               "val_loss": val_loss, "val_acc": val_acc,
               "trainable": sum(p.numel() for p in params), "sec_epoch": time.perf_counter() - t0}
        hist.append(row)
        if report:
            report(row)
    return model, hist


# --------------------------------------------------------------------------
# 3) Ray Tune
# --------------------------------------------------------------------------

def _ray_report():
    try:
        from ray.tune import report          # Ray 2.4x 이후
        return report
    except ImportError:
        from ray.train import report         # 예전 버전
        return report


def _wandb_run(config):
    """trial 하나를 W&B run 하나로 남긴다. 로그인이 없거나 실패하면 None을 돌려주고 그냥 넘어간다."""
    if os.environ.get("WANDB_DISABLED", "").lower() in ("1", "true"):
        return None
    try:
        import wandb
        return wandb.init(
            project=os.environ.get("WANDB_PROJECT", "e8_tune"),
            entity=os.environ.get("WANDB_ENTITY"),
            name=f"{config['backbone']}-{config['unfreeze']}-{config['loss']}-lr{config['lr']:g}",
            group=f"{config['backbone']}-{config['unfreeze']}",
            config=config,
            reinit=True,
        )
    except Exception as e:                      # 로그인 없음, 네트워크 없음 등
        print(f"wandb 사용 안 함: {e}", flush=True)
        return None


def trainable(config, train_enc=None, val_enc=None, pad_id=0, threads=2, device="cpu"):
    torch.set_num_threads(threads)
    report = _ray_report()
    run = _wandb_run(config)

    def report_and_log(row):
        if run is not None:
            run.log({"train/loss": row["train_loss"], "train/acc": row["train_acc"],
                     "val/loss": row["val_loss"], "val/acc": row["val_acc"],
                     "sec_epoch": row["sec_epoch"]}, step=row["epoch"])
        report(row)

    train_classifier(config, train_enc, val_enc, pad_id, torch.device(device), report=report_and_log)
    if run is not None:
        run.finish()


def load_cls_data(tok, n_train, n_val):
    max_len = LIGHT_CONFIG["context_length"]
    tr = load_sentiment_jsonl(DATA / "nsmc_sentiment_train.jsonl", limit=n_train)
    va = load_sentiment_jsonl(DATA / "nsmc_sentiment_val.jsonl", limit=n_val)
    t0 = time.perf_counter()
    tr_enc, va_enc = encode_rows(tr, tok, max_len), encode_rows(va, tok, max_len)
    print(f"encode {time.perf_counter() - t0:.1f}s | train {len(tr_enc)} / val {len(va_enc)} "
          f"| 긍정 비율 train {sum(l for _, l in tr_enc) / len(tr_enc):.3f}", flush=True)
    return tr_enc, va_enc


def cmd_tune(a):
    import ray
    from ray import tune
    from ray.tune.schedulers import ASHAScheduler
    try:
        from ray.tune import RunConfig
    except ImportError:
        from ray.train import RunConfig

    for b in a.backbones:
        if not ckpt_path(b).exists():
            sys.exit(f"{ckpt_path(b)} 없음. 먼저 pretrain 단계를 실행하세요.")
    tok = load_tokenizer()
    if a.quick:
        a.n_train, a.n_val, a.epochs, a.lrs = 400, 200, 2, [3e-4]
    tr_enc, va_enc = load_cls_data(tok, a.n_train, a.n_val)

    space = {
        "backbone": tune.grid_search(a.backbones),
        "unfreeze": tune.grid_search(a.unfreeze),
        "loss": tune.grid_search(a.losses),
        "lr": tune.grid_search(a.lrs),
        "batch_size": a.batch_size,
        "weight_decay": 0.1,
        "epochs": a.epochs,
    }
    # worker 프로세스도 src/를 import하고 같은 W&B 설정을 쓰도록 경로와 환경변수를 넘긴다
    pypath = os.pathsep.join([str(ROOT / "src"), str(HERE), os.environ.get("PYTHONPATH", "")])
    env_vars = {"PYTHONPATH": pypath}
    for k in ("WANDB_PROJECT", "WANDB_ENTITY", "WANDB_MODE", "WANDB_DISABLED", "WANDB_DIR",
              "WANDB_BASE_URL", "WANDB_API_KEY"):
        if os.environ.get(k):
            env_vars[k] = os.environ[k]
    ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=a.num_cpus,
             runtime_env={"env_vars": env_vars})
    fn = tune.with_parameters(trainable, train_enc=tr_enc, val_enc=va_enc, pad_id=tok.get_pad_id(),
                              threads=a.cpus_per_trial, device=a.device)
    tuner = tune.Tuner(
        tune.with_resources(fn, {"cpu": a.cpus_per_trial}),
        param_space=space,
        tune_config=tune.TuneConfig(
            metric="val_acc", mode="max",
            scheduler=ASHAScheduler(max_t=a.epochs, grace_period=1, reduction_factor=2) if a.asha else None,
        ),
        run_config=RunConfig(name="e8_tune", storage_path=str(Path(a.storage).expanduser().resolve()),
                             verbose=1),
    )
    results = tuner.fit()

    rows = []
    for r in results:
        if r.error or r.metrics_dataframe is None or r.metrics_dataframe.empty:
            print("실패한 trial:", r.config, r.error)
            continue
        df = r.metrics_dataframe
        best_i = df["val_acc"].idxmax()
        rows.append({**{k: r.config[k] for k in ("backbone", "unfreeze", "loss", "lr")},
                     "best_val_acc": round(float(df.loc[best_i, "val_acc"]), 4),
                     "best_epoch": int(df.loc[best_i, "epoch"]),
                     "val_loss_at_best": round(float(df.loc[best_i, "val_loss"]), 4),
                     "train_acc_at_best": round(float(df.loc[best_i, "train_acc"]), 4),
                     "train_loss_at_best": round(float(df.loc[best_i, "train_loss"]), 4),
                     "epochs_run": int(df["epoch"].max()),
                     "trainable": int(df["trainable"].iloc[0]),
                     "sec_epoch": round(float(df["sec_epoch"].mean()), 1)})
    import pandas as pd
    table = pd.DataFrame(rows).sort_values("best_val_acc", ascending=False)
    table.to_csv(TUNE_CSV, index=False)
    print(table.to_string(index=False))
    best = table.iloc[0].to_dict()
    TUNE_JSON.write_text(json.dumps({"best": best, "n_train": a.n_train, "n_val": a.n_val,
                                     "epochs": a.epochs, "batch_size": a.batch_size,
                                     "asha": a.asha}, ensure_ascii=False, indent=1, default=float))
    print("\n가장 좋은 조합:", best)
    print("저장:", TUNE_CSV.name, TUNE_JSON.name)


# --------------------------------------------------------------------------
# 4) final: 고른 조합을 시드 3개로 다시 학습하고 test에서 한 번 잰다
# --------------------------------------------------------------------------

def cmd_final(a):
    info = json.loads(TUNE_JSON.read_text())
    b = info["best"]
    config = {"backbone": b["backbone"], "unfreeze": b["unfreeze"], "loss": b["loss"], "lr": float(b["lr"]),
              "batch_size": info["batch_size"], "weight_decay": 0.1, "epochs": int(b["best_epoch"])}
    device = torch.device(a.device)
    tok = load_tokenizer()
    tr_enc, va_enc = load_cls_data(tok, info["n_train"], info["n_val"])
    te = load_sentiment_jsonl(DATA / "nsmc_sentiment_test.jsonl", limit=a.n_test)
    te_enc = encode_rows(te, tok, LIGHT_CONFIG["context_length"])
    out = {"config": config, "n_test": len(te_enc), "seeds": {}}
    best_acc = -1.0
    for seed in a.seeds:
        model, hist = train_classifier(config, tr_enc, va_enc, tok.get_pad_id(), device, seed=seed)
        test_loss, test_acc = cls_eval(model, te_enc, tok.get_pad_id(), config["loss"], device)
        last = hist[-1]
        out["seeds"][seed] = {"train_loss": last["train_loss"], "train_acc": last["train_acc"],
                              "val_loss": last["val_loss"], "val_acc": last["val_acc"],
                              "test_loss": test_loss, "test_acc": test_acc}
        if test_acc > best_acc:       # 가장 좋은 시드의 분류기를 저장해 둔다
            best_acc = test_acc
            torch.save({"model_state_dict": model.state_dict(), "config": config, "seed": seed},
                       DATA / "e8_classifier.pth")
        print(f"seed {seed}: train {last['train_loss']:.4f}/{last['train_acc']:.4f} | "
              f"val {last['val_loss']:.4f}/{last['val_acc']:.4f} | "
              f"test {test_loss:.4f}/{test_acc:.4f}", flush=True)
    accs = [v["test_acc"] for v in out["seeds"].values()]
    out["test_acc_mean"] = sum(accs) / len(accs)
    out["test_acc_range"] = [min(accs), max(accs)]
    FINAL_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"test acc 평균 {out['test_acc_mean']:.4f} (범위 {min(accs):.4f}~{max(accs):.4f}) → {FINAL_JSON.name}")


# --------------------------------------------------------------------------
# 5) plot
# --------------------------------------------------------------------------

def cmd_plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    plt.rcParams["font.family"] = ["AppleGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"]
    plt.rcParams["axes.unicode_minus"] = False

    df = pd.read_csv(TUNE_CSV)
    # 조합마다 lr 중 가장 좋은 값
    g = df.groupby(["backbone", "unfreeze", "loss"])["best_val_acc"].max().reset_index()
    names = {"head": "출력층만", "last1": "마지막 블록\n+ 출력층", "all": "전체"}
    bb_names = {"light": "과제 기본 (차원 128 · 블록 2)", "e7best": "Day 7 조합 (차원 384 · 블록 8)"}
    order = [u for u in ["head", "last1", "all"] if u in set(g["unfreeze"])]
    bbs = [b for b in ["light", "e7best"] if b in set(g["backbone"])]
    fig, axes = plt.subplots(1, len(bbs), figsize=(6.2 * len(bbs), 4.8), sharey=True, squeeze=False)
    COL = {"ce": "#257de0", "bce": "#f47230"}
    for ax, bb in zip(axes[0], bbs):
        sub = g[g["backbone"] == bb]
        for j, loss in enumerate(["ce", "bce"]):
            ys = [sub[(sub.unfreeze == u) & (sub.loss == loss)]["best_val_acc"].max() for u in order]
            xs = [i + (j - 0.5) * 0.36 for i in range(len(order))]
            bars = ax.bar(xs, [y * 100 for y in ys], width=0.34, color=COL[loss],
                          label="교차 엔트로피 (출력 2개)" if loss == "ce" else "BCE (출력 1개)")
            for x, y in zip(xs, ys):
                if y == y:
                    ax.text(x, y * 100 + 0.3, f"{y * 100:.1f}", ha="center", fontsize=9)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([names[u] for u in order])
        ax.set_title(bb_names[bb], fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    lo = g["best_val_acc"].min() * 100
    axes[0][0].set_ylim(min(lo, 50) - 3, min(100, g["best_val_acc"].max() * 100 + 3))
    for ax in axes[0]:
        ax.axhline(50, color="#9c9c9c", lw=1, ls="--")
    axes[0][0].text(-0.45, 50.3, "50% = 찍기", color="#666", fontsize=8.5)
    axes[0][0].set_ylabel("val 정확도 (%)\n세 lr 중 가장 좋은 값")
    axes[0][0].legend(frameon=False, loc="upper left")
    fig.suptitle("Day 8 감성 분류: 학습 범위 · loss · backbone 별 val 정확도", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(HERE / "e8_tune_overview.png", dpi=160)
    print("저장: e8_tune_overview.png")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    default_dev = "mps" if torch.backends.mps.is_available() else "cpu"

    p = sub.add_parser("pretrain")
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    p.add_argument("--lm-chars", type=int, default=None,
                   help="사전 학습에 쓸 글자 수. 생략하면 LIGHT_DATA의 10만 자. 0이면 전체")
    p.add_argument("--slow-bpe", action="store_true",
                   help="기본 BPETokenizer로 encode한다. 생략하면 결과가 같고 더 빠른 FastBPETokenizer를 쓴다")
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--patience", type=int, default=6, help="val이 이 횟수만큼 연속으로 안 좋아지면 멈춤")
    p.add_argument("--device", default=default_dev)

    p = sub.add_parser("tune")
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    p.add_argument("--unfreeze", nargs="+", default=["head", "last1", "all"])
    p.add_argument("--losses", nargs="+", default=["ce", "bce"])
    p.add_argument("--lrs", nargs="+", type=float, default=[1e-4, 3e-4, 1e-3])
    p.add_argument("--n-train", type=int, default=6000)
    p.add_argument("--n-val", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--cpus-per-trial", type=int, default=2)
    p.add_argument("--num-cpus", type=int, default=None, help="Ray가 쓸 CPU 수 (기본: 전부)")
    p.add_argument("--device", default="cpu", help="trial 안에서 쓸 장치. 여러 trial이 동시에 돌아서 기본은 cpu")
    p.add_argument("--asha", action="store_true", help="성적 나쁜 trial을 1 epoch 뒤 조기 종료")
    p.add_argument("--storage", default="~/ray_results")
    p.add_argument("--quick", action="store_true", help="아주 작은 설정으로 동작만 확인")

    p = sub.add_parser("final")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n-test", type=int, default=10000)
    p.add_argument("--device", default=default_dev)

    sub.add_parser("plot")
    a = ap.parse_args()
    {"pretrain": cmd_pretrain, "tune": cmd_tune, "final": cmd_final, "plot": cmd_plot}[a.cmd](a)


if __name__ == "__main__":
    main()
