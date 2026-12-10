"""
Day 8 감성 분류: 과제 코드(src/finetune.py) + DDP (GPU 여러 장).

e8_assignment_finetune.py와 같은 학습을 하되, GPU 여러 장에 배치를 나눠 돌린다.
Kaggle Notebooks의 "GPU T4 x2"에서 쓰려고 만든 파일이다.

과제 코드를 그대로 쓰는 부분:
  - prepare_for_classification, last_token_logits   (학생 구현)
  - NSMCDataset, load_sentiment_jsonl              (데이터)
  - calc_loss_batch                                (분류 CE 손실)

train_classifier_simple은 쓰지 않는다. 이유는 두 가지다.
  1) DistributedSampler.set_epoch를 매 epoch 불러야 rank마다 다른 순서를 보는데,
     과제 루프에는 그 자리가 없다. 안 부르면 모든 epoch에서 같은 분할을 반복한다.
  2) 평가를 rank마다 따로 하면 각자 자기 몫만 본 값이 나온다.
     all_reduce로 합쳐야 전체 val 지표가 된다.
학습 수식 자체는 과제와 같다. AdamW + CE + grad clip 없음(과제와 동일).

실행 (GPU 2장):
    torchrun --nproc_per_node=2 e8_assignment_finetune_ddp.py \
        --data-dir /kaggle/input/<슬러그> --out-dir /kaggle/working/e8 \
        --lr 1e-4 --drop-rate 0.2 --epochs 8 --batch-size 32

GPU 1장이나 CPU에서도 그냥 python으로 돌아간다 (world_size=1).
    python e8_assignment_finetune_ddp.py --epochs 3

배치 크기 주의:
    --batch-size는 rank 하나가 쓰는 크기다. GPU 2장이면 실효 배치는 2배가 된다.
    e8_assignment_finetune.py의 batch 64와 맞추려면 --batch-size 32로 둔다.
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
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from bpe import BPETokenizer  # noqa: E402
from configs import LIGHT_DATA  # noqa: E402
from finetune import (  # noqa: E402
    NSMCDataset,
    last_token_logits,
    load_sentiment_jsonl,
    prepare_for_classification,
)
from model import GPTModel  # noqa: E402


# --------------------------------------------------------------------------
# 분산 환경 준비
# --------------------------------------------------------------------------

def setup_dist():
    """torchrun이 넣어주는 환경변수를 읽어 process group을 만든다.

    torchrun 없이 그냥 실행하면 world_size=1로 두고 분산을 쓰지 않는다.
    """
    if "RANK" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 0, 1, device, False

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return rank, local_rank, world_size, device, True


def is_main(rank):
    return rank == 0


def log(rank, *args, **kwargs):
    if is_main(rank):
        print(*args, flush=True, **kwargs)


def set_all_seeds(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# 데이터: rank 0만 encode하고 나머지는 결과를 읽는다
# --------------------------------------------------------------------------

def encode_cache(data_dir, cache_dir, tok, split, limit, max_length, rank, distributed):
    """NSMCDataset이 만든 (input_ids, label)을 .pt로 캐싱한다.

    encode는 CPU에서 수백 초가 걸리는데 rank마다 따로 하면 그만큼 낭비다.
    rank 0이 만들고 나머지는 barrier로 기다렸다가 읽는다.
    내용은 NSMCDataset의 출력과 같다 (오른쪽 pad, max_length로 자름).
    """
    cache = Path(cache_dir) / f"enc_{split}_{limit}_{max_length}.pt"
    if is_main(rank) and not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        rows = load_sentiment_jsonl(Path(data_dir) / f"nsmc_sentiment_{split}.jsonl", limit=limit)
        ds = NSMCDataset(rows, tok, max_length=max_length, pad_token_id=tok.get_pad_id())
        x = torch.stack([ds[i][0] for i in range(len(ds))])
        y = torch.stack([ds[i][1] for i in range(len(ds))])
        torch.save({"x": x, "y": y}, cache)
        print(f"encode {split} {len(ds)}개 {time.perf_counter() - t0:.1f}s → {cache.name}", flush=True)
    if distributed:
        dist.barrier()
    d = torch.load(cache, map_location="cpu", weights_only=True)
    return TensorDataset(d["x"], d["y"])


def load_tokenizer(data_dir):
    name = Path(LIGHT_DATA["vocab_path"]).name
    path = Path(data_dir) / name
    if not path.exists():
        path = ROOT / LIGHT_DATA["vocab_path"]
    return BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(str(path))


def build_model(ckpt_file, drop_rate, unfreeze, device):
    """사전 학습 backbone을 분류 모델로 바꾼다. DDP로 감싸기 전 단계."""
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    cfg = dict(ckpt["config"])
    cfg["drop_rate"] = drop_rate
    model = GPTModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    model = prepare_for_classification(model, num_classes=2)   # 학생 구현
    if unfreeze == "all":
        for p in model.parameters():
            p.requires_grad = True
    elif unfreeze == "head":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.out_head.parameters():
            p.requires_grad = True
    return model.to(device), cfg


# --------------------------------------------------------------------------
# 평가: rank마다 자기 몫을 재고 all_reduce로 합친다
# --------------------------------------------------------------------------

@torch.no_grad()
def dist_eval(core, loader, device, pad_id, world_size, distributed):
    """loss 합·정답 수·샘플 수를 모아서 더한 뒤 나눈다.

    rank마다 평균을 내고 그 평균을 또 평균하면, 샘플 수가 다를 때 값이 틀어진다.
    그래서 합계를 reduce하고 마지막에 한 번만 나눈다.
    """
    core.eval()
    loss_sum = torch.zeros(1, device=device)
    correct = torch.zeros(1, device=device)
    total = torch.zeros(1, device=device)
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = last_token_logits(core, x, pad_id)                 # 학생 구현
        loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
        loss_sum += loss
        correct += (logits.argmax(dim=-1) == y).sum()
        total += y.numel()
    if distributed and world_size > 1:
        for t in (loss_sum, correct, total):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
    core.train()
    n = max(total.item(), 1.0)
    return loss_sum.item() / n, correct.item() / n


# --------------------------------------------------------------------------

def main():
    a = parse_args()
    rank, local_rank, world_size, device, distributed = setup_dist()
    set_all_seeds(a.seed)
    out_dir = Path(a.out_dir)
    if is_main(rank):
        out_dir.mkdir(parents=True, exist_ok=True)

    log(rank, f"world_size={world_size} device={device} "
              f"실효 배치={a.batch_size * world_size} (rank당 {a.batch_size})")

    ckpt_file = Path(a.backbone_ckpt)
    if not ckpt_file.exists():
        sys.exit(f"backbone 체크포인트 없음: {ckpt_file}")
    ctx = torch.load(ckpt_file, map_location="cpu", weights_only=True)["config"]["context_length"]

    tok = load_tokenizer(a.data_dir)
    cache_dir = a.cache_dir or out_dir
    train_ds = encode_cache(a.data_dir, cache_dir, tok, "train", a.n_train, ctx, rank, distributed)
    val_ds = encode_cache(a.data_dir, cache_dir, tok, "val", a.n_val, ctx, rank, distributed)
    test_ds = encode_cache(a.data_dir, cache_dir, tok, "test", a.n_test, ctx, rank, distributed) \
        if a.n_test else None
    pad_id = tok.get_pad_id()

    # DistributedSampler가 rank마다 겹치지 않는 몫을 준다.
    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank,
                                       shuffle=True, drop_last=True) if distributed else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank,
                                     shuffle=False, drop_last=False) if distributed else None
    tr_dl = DataLoader(train_ds, batch_size=a.batch_size, sampler=train_sampler,
                       shuffle=(train_sampler is None), drop_last=True, num_workers=a.workers,
                       pin_memory=torch.cuda.is_available())
    va_dl = DataLoader(val_ds, batch_size=a.eval_batch_size, sampler=val_sampler,
                       shuffle=False, num_workers=a.workers,
                       pin_memory=torch.cuda.is_available())

    core, cfg = build_model(ckpt_file, a.drop_rate, a.unfreeze, device)
    model = core
    if distributed and world_size > 1:
        model = DDP(core, device_ids=[local_rank] if device.type == "cuda" else None,
                    output_device=local_rank if device.type == "cuda" else None,
                    find_unused_parameters=False)
    params = [p for p in core.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    log(rank, f"학습 parameter {sum(p.numel() for p in params):,} / "
              f"전체 {sum(p.numel() for p in core.parameters()):,}")

    run = None
    if is_main(rank) and not a.no_wandb:
        import wandb
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "e8_ddp"),
                         entity=os.environ.get("WANDB_ENTITY"),
                         name=f"ddp{world_size}-lr{a.lr:g}-drop{a.drop_rate}-{a.unfreeze}",
                         config={"lr": a.lr, "drop_rate": a.drop_rate, "unfreeze": a.unfreeze,
                                 "weight_decay": a.weight_decay, "batch_size": a.batch_size,
                                 "effective_batch": a.batch_size * world_size,
                                 "world_size": world_size, "epochs": a.epochs,
                                 "n_train": a.n_train, "n_val": a.n_val, "seed": a.seed})

    better = (lambda x, y: x < y - 1e-5) if a.monitor == "val_loss" else (lambda x, y: x > y + 1e-5)
    best = math.inf if a.monitor == "val_loss" else -math.inf
    best_epoch, bad, hist = 0, 0, []
    ckpt_out = out_dir / "e8_ddp_classifier.pth"

    for epoch in range(1, a.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)      # 이게 없으면 매 epoch 같은 순서를 본다
        model.train()
        t0 = time.perf_counter()
        for x, y in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = last_token_logits(model, x, pad_id)             # 학생 구현
            loss = torch.nn.functional.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()                                          # DDP가 여기서 gradient를 평균낸다
            opt.step()
        sec = time.perf_counter() - t0

        train_loss, train_acc = dist_eval(core, tr_dl, device, pad_id, world_size, distributed)
        val_loss, val_acc = dist_eval(core, va_dl, device, pad_id, world_size, distributed)
        row = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
               "val_loss": val_loss, "val_acc": val_acc, "sec_epoch": sec}
        hist.append(row)
        log(rank, f"epoch {epoch}: train {train_loss:.4f}/{train_acc:.4f} | "
                  f"val {val_loss:.4f}/{val_acc:.4f} | {sec:.1f}s")
        if run:
            run.log({"train/loss": train_loss, "train/acc": train_acc,
                     "val/loss": val_loss, "val/acc": val_acc,
                     "time/sec_epoch": sec}, step=epoch)

        # all_reduce로 모든 rank가 같은 값을 보므로 종료 판단도 저절로 같아진다
        cur = row[a.monitor]
        if better(cur, best):
            best, best_epoch, bad = cur, epoch, 0
            if is_main(rank):
                torch.save({"model_state_dict": core.state_dict(), "config": cfg,
                            "train_config": {"lr": a.lr, "drop_rate": a.drop_rate,
                                             "unfreeze": a.unfreeze, "epochs": epoch,
                                             "batch_size": a.batch_size,
                                             "effective_batch": a.batch_size * world_size},
                            "epoch": epoch, "val_loss": val_loss, "val_acc": val_acc},
                           ckpt_out)
        else:
            bad += 1
            if a.patience and bad >= a.patience:
                log(rank, f"조기 종료: {a.monitor}가 {a.patience}번 연속 나빠짐 "
                          f"(best {best:.4f} @ epoch {best_epoch})")
                break

    result = {"world_size": world_size, "best": best, "best_epoch": best_epoch,
              "monitor": a.monitor, "history": hist,
              "config": {"lr": a.lr, "drop_rate": a.drop_rate, "unfreeze": a.unfreeze,
                         "weight_decay": a.weight_decay, "batch_size": a.batch_size,
                         "effective_batch": a.batch_size * world_size,
                         "epochs": a.epochs, "seed": a.seed,
                         "n_train": a.n_train, "n_val": a.n_val}}

    if test_ds is not None:
        test_sampler = DistributedSampler(test_ds, num_replicas=world_size, rank=rank,
                                          shuffle=False, drop_last=False) if distributed else None
        te_dl = DataLoader(test_ds, batch_size=a.eval_batch_size, sampler=test_sampler,
                           shuffle=False, num_workers=a.workers)
        # best 시점 가중치로 test를 잰다
        if ckpt_out.exists():
            state = torch.load(ckpt_out, map_location="cpu", weights_only=True)["model_state_dict"]
            core.load_state_dict(state)
            core.to(device)
        test_loss, test_acc = dist_eval(core, te_dl, device, pad_id, world_size, distributed)
        result["test_loss"], result["test_acc"] = test_loss, test_acc
        log(rank, f"test {test_loss:.4f}/{test_acc:.4f} (epoch {best_epoch} 가중치)")
        if run:
            run.summary["test_loss"] = test_loss
            run.summary["test_acc"] = test_acc

    if is_main(rank):
        (out_dir / "e8_ddp_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
        log(rank, f"저장: {out_dir / 'e8_ddp_result.json'}, {ckpt_out}")
    if run:
        run.finish()
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(HERE))
    ap.add_argument("--cache-dir", default=None, help="encode 캐시를 둘 곳. 기본은 out-dir")
    ap.add_argument("--backbone-ckpt", default=str(ROOT / "data" / "e8_backbone_e7best.pth"))
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--drop-rate", type=float, default=0.1)
    ap.add_argument("--unfreeze", default="all", choices=["head", "last1", "all"])
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=32, help="rank 하나가 쓰는 배치 크기")
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2, help="0이면 조기 종료 끔")
    ap.add_argument("--monitor", default="val_loss", choices=["val_loss", "val_acc"])
    ap.add_argument("--n-train", type=int, default=24000)
    ap.add_argument("--n-val", type=int, default=6000)
    ap.add_argument("--n-test", type=int, default=10000, help="0이면 test 평가 안 함")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-wandb", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    main()
