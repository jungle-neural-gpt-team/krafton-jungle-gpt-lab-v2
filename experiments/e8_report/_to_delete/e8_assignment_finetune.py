"""
Day 8 감성 분류: 과제 코드(src/finetune.py) + Ray Tune + W&B.

과제 코드를 그대로 쓴다:
  - prepare_for_classification, last_token_logits   (학생 구현)
  - NSMCDataset, load_sentiment_jsonl              (데이터)
  - train_classifier_simple                        (교재 6.7 학습 루프)
  - calc_loss_loader, calc_accuracy_loader         (평가)

여기서 더한 것은 세 가지뿐이다.
  1) Ray Tune 그리드 탐색 (lr x drop_rate)
  2) W&B epoch 단위 기록 (train/val loss, train/val acc)
  3) val 기준 조기 종료 + best checkpoint 저장

손실은 과제와 같은 CE(출력 2개)만 쓴다. BCE는 쓰지 않는다.

학습 루프는 train_classifier_simple을 num_epochs=1로 한 epoch씩 호출해서 돌린다.
optimizer를 그대로 넘기므로 상태가 이어지고, epoch 사이에서 평가·기록·조기 종료를 할 수 있다.
과제 루프 안의 평가는 eval_iter 배치만 보므로(근사치) 지표는 밖에서 전체 val로 다시 잰다.

실행:
    python e8_assignment_finetune.py tune  --n-train 24000 --n-val 6000 --epochs 8
    python e8_assignment_finetune.py final --seeds 0 1 2

Kaggle(T4 x2)에서:
    python e8_assignment_finetune.py tune --gpus-per-trial 0.5 \
        --data-dir /kaggle/input/<슬러그> --out-dir /kaggle/working/e8

DDP 버전은 e8_assignment_finetune_ddp.py에 따로 있다.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from bpe import BPETokenizer  # noqa: E402
from configs import LIGHT_DATA  # noqa: E402
from finetune import (  # noqa: E402
    NSMCDataset,
    calc_accuracy_loader,
    calc_loss_loader,
    load_sentiment_jsonl,
    prepare_for_classification,
    train_classifier_simple,
)
from model import GPTModel  # noqa: E402


# --------------------------------------------------------------------------
# 공통
# --------------------------------------------------------------------------

def set_all_seeds(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokenizer(data_dir):
    """vocab 파일만 data_dir에서 찾고, 없으면 저장소 기본 경로를 쓴다."""
    name = Path(LIGHT_DATA["vocab_path"]).name
    path = Path(data_dir) / name
    if not path.exists():
        path = ROOT / LIGHT_DATA["vocab_path"]
    return BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(str(path))


def build_datasets(data_dir, tok, max_length, n_train, n_val, n_test=0):
    """NSMCDataset은 생성할 때 전부 encode한다. 한 번만 만들어 모든 trial이 공유한다."""
    d = Path(data_dir)
    pad = tok.get_pad_id()
    t0 = time.perf_counter()
    train_rows = load_sentiment_jsonl(d / "nsmc_sentiment_train.jsonl", limit=n_train)
    val_rows = load_sentiment_jsonl(d / "nsmc_sentiment_val.jsonl", limit=n_val)
    train_ds = NSMCDataset(train_rows, tok, max_length=max_length, pad_token_id=pad)
    val_ds = NSMCDataset(val_rows, tok, max_length=max_length, pad_token_id=pad)
    test_ds = None
    if n_test:
        test_rows = load_sentiment_jsonl(d / "nsmc_sentiment_test.jsonl", limit=n_test)
        test_ds = NSMCDataset(test_rows, tok, max_length=max_length, pad_token_id=pad)
    pos = sum(r["label"] for r in train_rows) / max(len(train_rows), 1)
    print(f"encode {time.perf_counter() - t0:.1f}s | train {len(train_ds)} / val {len(val_ds)}"
          + (f" / test {len(test_ds)}" if test_ds else "")
          + f" | 긍정 비율 train {pos:.3f}", flush=True)
    return train_ds, val_ds, test_ds


def build_model(ckpt_file, drop_rate, unfreeze, device):
    """사전 학습 backbone을 읽어 분류 모델로 바꾼다.

    drop_rate는 Dropout 확률일 뿐 파라미터가 아니라서,
    사전 학습 가중치를 그대로 로드한 채 값만 바꿔도 된다.
    model.py에서 이 값 하나가 drop_emb / drop_shortcut / attention dropout 세 곳에 쓰인다.
    """
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    cfg = dict(ckpt["config"])
    cfg["drop_rate"] = drop_rate
    model = GPTModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    model = prepare_for_classification(model, num_classes=2)   # 학생 구현 (last1 + out_head)
    if unfreeze == "all":
        for p in model.parameters():
            p.requires_grad = True
    elif unfreeze == "head":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.out_head.parameters():
            p.requires_grad = True
    # "last1"은 prepare_for_classification이 만든 상태 그대로
    return model.to(device), cfg


@torch.no_grad()
def full_eval(model, loader, device, pad_id):
    """과제 평가 함수로 전체를 한 번 잰다 (num_batches=None)."""
    loss = calc_loss_loader(loader, model, device, num_batches=None, pad_token_id=pad_id)
    acc = calc_accuracy_loader(loader, model, device, num_batches=None, pad_token_id=pad_id)
    return loss, acc


def run_one(config, train_ds, val_ds, pad_id, device, seed=0,
            on_epoch=None, ckpt_out=None, patience=0, monitor="val_loss"):
    """한 설정을 학습한다. 과제의 train_classifier_simple을 epoch마다 한 번씩 호출한다.

    on_epoch(row)  : epoch이 끝날 때마다 부르는 콜백 (Ray Tune report / W&B log)
    ckpt_out       : monitor 기준이 좋아질 때 저장할 경로 (None이면 저장 안 함)
    patience       : monitor가 이 횟수만큼 연속으로 나빠지면 멈춤 (0이면 끄기)
    """
    set_all_seeds(seed)
    model, cfg = build_model(config["ckpt_file"], config["drop_rate"], config["unfreeze"], device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=config["lr"], weight_decay=config["weight_decay"])

    tr_dl = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True, drop_last=True)
    va_dl = DataLoader(val_ds, batch_size=128, shuffle=False)

    better = (lambda a, b: a < b - 1e-5) if monitor == "val_loss" else (lambda a, b: a > b + 1e-5)
    best = math.inf if monitor == "val_loss" else -math.inf
    best_epoch, bad, hist = 0, 0, []

    for epoch in range(1, config["epochs"] + 1):
        t0 = time.perf_counter()
        # 과제 루프로 한 epoch 학습. 루프 안의 평가는 끄다시피 두고(아래) 지표는 밖에서 전체로 잰다.
        train_classifier_simple(model, tr_dl, va_dl, opt, device, num_epochs=1,
                                eval_freq=10 ** 9, eval_iter=1, pad_token_id=pad_id)
        train_loss, train_acc = full_eval(model, tr_dl, device, pad_id)
        val_loss, val_acc = full_eval(model, va_dl, device, pad_id)
        row = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
               "val_loss": val_loss, "val_acc": val_acc,
               "sec_epoch": time.perf_counter() - t0}
        hist.append(row)
        if on_epoch:
            on_epoch(row)

        cur = row[monitor]
        if better(cur, best):
            best, best_epoch, bad = cur, epoch, 0
            if ckpt_out:
                Path(ckpt_out).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model_state_dict": model.state_dict(), "config": cfg,
                            "train_config": config, "epoch": epoch, "seed": seed,
                            "val_loss": val_loss, "val_acc": val_acc}, ckpt_out)
        else:
            bad += 1
            if patience and bad >= patience:
                print(f"  조기 종료: {monitor}가 {patience}번 연속 나빠짐 (best {best:.4f} @ epoch {best_epoch})",
                      flush=True)
                break
    return model, hist, {"best": best, "best_epoch": best_epoch, "monitor": monitor}


# --------------------------------------------------------------------------
# Ray Tune
# --------------------------------------------------------------------------

def _tune_report(row):
    try:
        from ray.tune import report
    except ImportError:
        from ray import tune
        report = tune.report
    report(row)


def trainable(config, train_ds=None, val_ds=None, pad_id=0, use_wandb=True, threads=2):
    torch.set_num_threads(threads)
    device = pick_device("cuda" if torch.cuda.is_available() else None)

    run = None
    if use_wandb:
        import wandb
        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "e8_tune_simple"),
            entity=os.environ.get("WANDB_ENTITY"),
            name=f"lr{config['lr']:g}-drop{config['drop_rate']}-{config['unfreeze']}",
            group=f"{config['unfreeze']}-ce",
            config={k: v for k, v in config.items() if k != "ckpt_file"},
            reinit=True,
        )

    def on_epoch(row):
        if run:
            run.log({"train/loss": row["train_loss"], "train/acc": row["train_acc"],
                     "val/loss": row["val_loss"], "val/acc": row["val_acc"]},
                    step=row["epoch"])
        _tune_report(row)

    try:
        run_one(config, train_ds, val_ds, pad_id, device,
                seed=config.get("seed", 0), on_epoch=on_epoch,
                patience=config.get("patience", 0), monitor=config.get("monitor", "val_loss"))
    finally:
        if run:
            run.finish()


def cmd_tune(a):
    import ray
    from ray import tune
    from ray.tune.schedulers import ASHAScheduler
    try:
        from ray.tune import RunConfig
    except ImportError:
        from ray.train import RunConfig
    import pandas as pd

    ckpt_file = Path(a.backbone_ckpt)
    if not ckpt_file.exists():
        sys.exit(f"backbone 체크포인트 없음: {ckpt_file}")

    tok = load_tokenizer(a.data_dir)
    ctx = torch.load(ckpt_file, map_location="cpu", weights_only=True)["config"]["context_length"]
    train_ds, val_ds, _ = build_datasets(a.data_dir, tok, ctx, a.n_train, a.n_val)

    space = {
        "lr": tune.grid_search(a.lrs),
        "drop_rate": tune.grid_search(a.drop_rates),
        "unfreeze": tune.grid_search(a.unfreeze),
        "weight_decay": a.weight_decay,
        "batch_size": a.batch_size,
        "epochs": a.epochs,
        "patience": a.patience,
        "monitor": a.monitor,
        "ckpt_file": str(ckpt_file.resolve()),
    }

    pypath = os.pathsep.join([str(ROOT / "src"), str(HERE), os.environ.get("PYTHONPATH", "")])
    env_vars = {"PYTHONPATH": pypath}
    for k in ("WANDB_PROJECT", "WANDB_ENTITY", "WANDB_MODE", "WANDB_DISABLED",
              "WANDB_BASE_URL", "WANDB_API_KEY"):
        if os.environ.get(k):
            env_vars[k] = os.environ[k]
    ray.init(num_cpus=a.num_cpus, num_gpus=a.num_gpus,
             runtime_env={"env_vars": env_vars}, ignore_reinit_error=True)

    # 스크립트로 실행하면 이 파일의 함수는 __main__ 소속이라, Ray가 함수와 전역(torch 모듈 등)을
    # 통째로 직렬화하려다 실패할 수 있다 (Kaggle torch 2.11 + Python 3.13: "cannot pickle 'GenericModule'").
    # 같은 파일을 일반 모듈로 import해서 넘기면 "모듈 이름 + 함수 이름"만 보내고 worker가 직접 import한다.
    sys.path.insert(0, str(HERE))
    import e8_assignment_finetune as _this_module
    fn = tune.with_parameters(_this_module.trainable, train_ds=train_ds, val_ds=val_ds,
                              pad_id=tok.get_pad_id(), use_wandb=not a.no_wandb,
                              threads=a.cpus_per_trial)
    resources = {"cpu": a.cpus_per_trial}
    if a.gpus_per_trial:
        resources["gpu"] = a.gpus_per_trial

    sched = None
    if a.asha:
        # val_loss는 낮을수록 좋고 val_acc는 높을수록 좋다
        mode = "min" if a.monitor == "val_loss" else "max"
        sched = ASHAScheduler(metric=a.monitor, mode=mode, max_t=a.epochs, grace_period=2)

    tuner = tune.Tuner(
        tune.with_resources(fn, resources),
        param_space=space,
        tune_config=tune.TuneConfig(scheduler=sched),
        run_config=RunConfig(name="e8_tune_simple",
                             storage_path=str(Path(a.storage).expanduser().resolve())),
    )
    results = tuner.fit()

    rows = []
    for r in results:
        df = r.metrics_dataframe
        if df is None or df.empty:
            continue
        i_loss = int(df["val_loss"].idxmin())
        i_acc = int(df["val_acc"].idxmax())
        rows.append({
            "lr": r.config["lr"], "drop_rate": r.config["drop_rate"], "unfreeze": r.config["unfreeze"],
            "best_val_loss": round(float(df.loc[i_loss, "val_loss"]), 4),
            "best_val_loss_epoch": int(df.loc[i_loss, "epoch"]),
            "val_acc_at_loss_best": round(float(df.loc[i_loss, "val_acc"]), 4),
            "best_val_acc": round(float(df.loc[i_acc, "val_acc"]), 4),
            "best_val_acc_epoch": int(df.loc[i_acc, "epoch"]),
            "val_loss_at_acc_best": round(float(df.loc[i_acc, "val_loss"]), 4),
            "epochs_run": int(df["epoch"].max()),
            "sec_epoch": round(float(df["sec_epoch"].mean()), 1),
        })
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sort_key = "best_val_loss" if a.monitor == "val_loss" else "best_val_acc"
    table = pd.DataFrame(rows).sort_values(sort_key, ascending=(a.monitor == "val_loss"))
    table.to_csv(out_dir / "e8_assign_trials.csv", index=False)
    print("\n" + table.to_string(index=False))

    b = table.iloc[0].to_dict()
    best_epoch = int(b["best_val_loss_epoch"] if a.monitor == "val_loss" else b["best_val_acc_epoch"])
    info = {"best": {"lr": float(b["lr"]), "drop_rate": float(b["drop_rate"]),
                     "unfreeze": b["unfreeze"], "best_epoch": best_epoch,
                     "best_val_loss": float(b["best_val_loss"]),
                     "best_val_acc": float(b["best_val_acc"])},
            "monitor": a.monitor, "batch_size": a.batch_size, "weight_decay": a.weight_decay,
            "n_train": a.n_train, "n_val": a.n_val, "epochs": a.epochs,
            "backbone_ckpt": str(ckpt_file.resolve())}
    (out_dir / "e8_assign_best.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print("\n가장 좋은 조합:", info["best"])
    print("저장:", out_dir / "e8_assign_trials.csv", out_dir / "e8_assign_best.json")


# --------------------------------------------------------------------------
# final: 고른 설정을 시드 여러 개로 다시 학습하고 test에서 한 번 잰다
# --------------------------------------------------------------------------

def cmd_final(a):
    out_dir = Path(a.out_dir)
    info = json.loads((out_dir / "e8_assign_best.json").read_text())
    b = info["best"]
    config = {"lr": b["lr"], "drop_rate": b["drop_rate"], "unfreeze": b["unfreeze"],
              "weight_decay": info["weight_decay"], "batch_size": info["batch_size"],
              "epochs": int(b["best_epoch"]), "ckpt_file": info["backbone_ckpt"]}
    print("최종 설정:", {k: v for k, v in config.items() if k != "ckpt_file"})

    device = pick_device(a.device)
    tok = load_tokenizer(a.data_dir)
    ctx = torch.load(config["ckpt_file"], map_location="cpu", weights_only=True)["config"]["context_length"]
    train_ds, val_ds, test_ds = build_datasets(a.data_dir, tok, ctx,
                                               info["n_train"], info["n_val"], a.n_test)
    pad = tok.get_pad_id()
    te_dl = DataLoader(test_ds, batch_size=128, shuffle=False)

    use_wandb = not a.no_wandb
    out = {"config": {k: v for k, v in config.items() if k != "ckpt_file"},
           "n_test": len(test_ds), "seeds": {}}
    best_acc, histories = -1.0, {}
    for seed in a.seeds:
        run = None
        if use_wandb:
            import wandb
            run = wandb.init(project=os.environ.get("WANDB_PROJECT", "e8_tune_simple"),
                             entity=os.environ.get("WANDB_ENTITY"),
                             name=f"final-seed{seed}", group="final",
                             config={**{k: v for k, v in config.items() if k != "ckpt_file"},
                                     "seed": seed},
                             reinit=True)

        def on_epoch(row, run=run):
            if run:
                run.log({"train/loss": row["train_loss"], "train/acc": row["train_acc"],
                         "val/loss": row["val_loss"], "val/acc": row["val_acc"]},
                        step=row["epoch"])

        model, hist, _ = run_one(config, train_ds, val_ds, pad, device, seed=seed,
                                 on_epoch=on_epoch, patience=0)
        test_loss, test_acc = full_eval(model, te_dl, device, pad)
        last = hist[-1]
        out["seeds"][seed] = {"train_loss": last["train_loss"], "train_acc": last["train_acc"],
                              "val_loss": last["val_loss"], "val_acc": last["val_acc"],
                              "test_loss": test_loss, "test_acc": test_acc}
        histories[seed] = hist
        if run:
            run.summary["test_loss"] = test_loss
            run.summary["test_acc"] = test_acc
            run.finish()
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({"model_state_dict": model.state_dict(), "train_config": config,
                        "seed": seed, "test_acc": test_acc}, out_dir / "e8_assign_classifier.pth")
        print(f"seed {seed}: val {last['val_loss']:.4f}/{last['val_acc']:.4f} | "
              f"test {test_loss:.4f}/{test_acc:.4f}", flush=True)

    accs = [v["test_acc"] for v in out["seeds"].values()]
    out["test_acc_mean"] = sum(accs) / len(accs)
    out["test_acc_range"] = [min(accs), max(accs)]
    out["history"] = histories
    (out_dir / "e8_assign_final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"test acc 평균 {out['test_acc_mean']:.4f} (범위 {min(accs):.4f}~{max(accs):.4f})")

    plot_history(histories[a.seeds[0]], out_dir / "e8_assign_curves.png")


def plot_history(hist, path):
    """train/val loss와 train/val acc를 한 장에 그린다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [r["epoch"] for r in hist]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax1.plot(ep, [r["train_loss"] for r in hist], label="train")
    ax1.plot(ep, [r["val_loss"] for r in hist], linestyle="-.", label="val")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend(); ax1.set_title("loss")
    ax2.plot(ep, [r["train_acc"] for r in hist], label="train")
    ax2.plot(ep, [r["val_acc"] for r in hist], linestyle="-.", label="val")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.legend(); ax2.set_title("accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    print("저장:", path)


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--data-dir", default=str(ROOT / "data"),
                       help="jsonl과 vocab이 있는 폴더. Kaggle이면 /kaggle/input/<슬러그>")
        p.add_argument("--out-dir", default=str(HERE), help="결과 csv/json/png를 쓸 폴더")
        p.add_argument("--backbone-ckpt", default=str(ROOT / "data" / "e8_backbone_e7best.pth"))
        p.add_argument("--no-wandb", action="store_true")

    p = sub.add_parser("tune")
    common(p)
    p.add_argument("--lrs", nargs="+", type=float, default=[5e-5, 1e-4, 2e-4])
    p.add_argument("--drop-rates", nargs="+", type=float, default=[0.1, 0.2, 0.3])
    p.add_argument("--unfreeze", nargs="+", default=["all"], choices=["head", "last1", "all"])
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=2, help="monitor가 연속으로 나빠지면 멈춤. 0이면 끔")
    p.add_argument("--monitor", default="val_loss", choices=["val_loss", "val_acc"])
    p.add_argument("--n-train", type=int, default=24000)
    p.add_argument("--n-val", type=int, default=6000)
    p.add_argument("--cpus-per-trial", type=int, default=2)
    p.add_argument("--gpus-per-trial", type=float, default=0.5,
                   help="0.5면 trial 2개가 GPU 하나를 나눠 쓴다. GPU가 없으면 0")
    p.add_argument("--num-cpus", type=int, default=None)
    p.add_argument("--num-gpus", type=int, default=None)
    p.add_argument("--asha", action="store_true", help="성적 나쁜 trial을 2 epoch 뒤 조기 종료")
    p.add_argument("--storage", default="~/ray_results")

    p = sub.add_parser("final")
    common(p)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n-test", type=int, default=10000)
    p.add_argument("--device", default=None)

    a = ap.parse_args()
    {"tune": cmd_tune, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
