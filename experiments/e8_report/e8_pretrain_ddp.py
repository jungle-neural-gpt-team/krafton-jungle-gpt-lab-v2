# -*- coding: utf-8 -*-
"""
사전 학습 + DDP (GPU 여러 장).  Light vocab · 파일 전체 · 조기 종료.

e8_tune_finetune.py pretrain과 같은 사전 학습을 하되, GPU 여러 장에 배치를 나눠 돌린다.
Kaggle "GPU T4 x2"에서 nsmc_lm_train.txt 전체(약 333만 자)로 백본을 만들려고 만든 파일이다.

과제 코드를 그대로 쓰는 부분:
  - GPTModel                (src/model.py)
  - GPTDatasetV1            (src/dataset.py, 학생 구현 슬라이딩 윈도)
  - calc_loss_batch         (src/train.py, 다음 토큰 CE)
  - LIGHT_CONFIG · LIGHT_TRAIN 학습 설정 (lr 3e-4, AdamW, weight decay 0.1, grad clip 1.0, dropout 0.1)

train_model_simple은 쓰지 않는다 (e8_assignment_finetune_ddp.py와 같은 이유).
  1) DistributedSampler.set_epoch를 epoch마다 불러야 rank마다 다른 조각을 본다.
  2) val loss를 rank마다 따로 재면 자기 몫만 본 값이라, all_reduce로 합쳐야 한다.
  3) 조기 종료: val이 최저일 때만 저장하고 patience번 연속 나빠지면 멈춘다.

실행:
    # GPU 2장 (rank당 배치 4 → 전체 배치 8, Light 설정과 같음)
    torchrun --nproc_per_node=2 experiments/e8_report/e8_pretrain_ddp.py --batch-size 4
    # GPU 1장 (속도 비교용, 전체 배치 8)
    python experiments/e8_report/e8_pretrain_ddp.py --batch-size 8 --out data/e8_backbone_e7best_full_1gpu.pth

결과:
    data/e8_backbone_e7best_full.pth   ← {"model_state_dict", "config"} (e8_backbone_e7best.pth와 같은 형식)
    <out-dir>/e8_pretrain_ddp.json     ← best val, 멈춘 step, ms/step, val 기록
미세 튜닝에 쓰려면:
    python experiments/e8_report/e8_assignment_finetune.py tune ... --backbone-ckpt data/e8_backbone_e7best_full.pth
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

from configs import LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN  # noqa: E402
from dataset import GPTDatasetV1  # noqa: E402
from model import GPTModel  # noqa: E402
from train import calc_loss_batch  # noqa: E402

BACKBONES = {
    "e7best": {**LIGHT_CONFIG, "emb_dim": 384, "n_layers": 8, "n_heads": 4},   # Day 7에서 고른 조합
    "e7wide": {**LIGHT_CONFIG, "emb_dim": 512, "n_layers": 8, "n_heads": 8},
    "light": {**LIGHT_CONFIG},                                                  # 과제 기본 (128 · 2)
}


# --------------------------------------------------------------------------
# 분산 환경
# --------------------------------------------------------------------------

def setup_dist():
    """torchrun이 넣어 주는 환경변수를 읽는다. 그냥 python으로 실행하면 world_size=1."""
    if "RANK" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, device, False
    rank, local_rank, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return rank, world, device, True


def log(rank, *args):
    if rank == 0:
        print(*args, flush=True)


def barrier(distributed):
    if distributed:
        dist.barrier()


# --------------------------------------------------------------------------
# 데이터: rank 0만 encode하고 .pt로 저장, 나머지는 기다렸다 읽는다
# --------------------------------------------------------------------------

def load_tokenizer(data_dir):
    name = Path(LIGHT_DATA["vocab_path"]).name
    path = Path(data_dir) / name
    try:
        from bpe_fast import FastBPETokenizer as Tok   # encode 결과는 BPETokenizer와 같고 훨씬 빠르다
    except ImportError:
        from bpe import BPETokenizer as Tok
    return Tok(vocab_size=LIGHT_DATA["vocab_size"]).load(str(path))


def build_split(data_dir, cache_dir, split, n_chars, ctx, rank, distributed):
    """GPTDatasetV1(학생 구현)로 (input, target) 쌍을 만들고 텐서로 묶어 캐시한다."""
    tag = "all" if n_chars is None else str(n_chars)
    cache = Path(cache_dir) / f"lm_{split}_{tag}_{ctx}.pt"
    if rank == 0 and not cache.exists():
        t0 = time.perf_counter()
        txt = (Path(data_dir) / f"nsmc_lm_{split}.txt").read_text(encoding="utf-8")
        txt = txt[:n_chars] if n_chars else txt
        ds = GPTDatasetV1(txt, load_tokenizer(data_dir), max_length=ctx, stride=ctx)
        x, y = torch.stack(ds.input_ids), torch.stack(ds.target_ids)
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"x": x, "y": y, "chars": len(txt)}, cache)
        print(f"[encode] {split}: {len(txt):,}자 → {len(x):,}개 시퀀스 ({time.perf_counter() - t0:.0f}s)", flush=True)
    barrier(distributed)
    d = torch.load(cache, weights_only=True)
    return d["x"], d["y"], d["chars"]


@torch.no_grad()
def eval_val(model, vx, vy, rank, world, device, distributed, batch_size=32):
    """val을 rank 수만큼 겹치지 않게 나눠 재고, 합계와 개수를 all_reduce해 정확한 평균을 낸다."""
    model.eval()
    idx = list(range(rank, len(vx), world))
    loss_sum = torch.zeros(1, device=device)
    count = torch.zeros(1, device=device)
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        loss = calc_loss_batch(vx[b], vy[b], model, device)          # 배치 평균
        loss_sum += loss * len(b)
        count += len(b)
    if distributed:
        dist.all_reduce(loss_sum)
        dist.all_reduce(count)
    model.train()
    return (loss_sum / count).item()


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="e7best", choices=list(BACKBONES))
    ap.add_argument("--emb-dim", type=int, default=None, help="backbone 설정의 차원을 덮어씀")
    ap.add_argument("--n-layers", type=int, default=None, help="backbone 설정의 블록 수를 덮어씀")
    ap.add_argument("--n-heads", type=int, default=None, help="backbone 설정의 헤드 수를 덮어씀")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out", default=None, help="체크포인트 경로. 기본 data/e8_backbone_<backbone>_full.pth")
    ap.add_argument("--out-dir", default=str(HERE), help="json 기록을 둘 폴더")
    ap.add_argument("--cache-dir", default=None, help="encode 캐시 폴더. 기본 out-dir")
    ap.add_argument("--lm-chars", type=int, default=0, help="사전 학습 글자 수. 0이면 파일 전체")
    ap.add_argument("--batch-size", type=int, default=4, help="rank 하나의 배치. 전체 배치 = 이 값 × GPU 수")
    ap.add_argument("--lr", type=float, default=LIGHT_TRAIN["learning_rate"])
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--patience", type=int, default=5, help="val이 이 횟수만큼 연속으로 안 좋아지면 멈춤")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-wandb", action="store_true")
    a = ap.parse_args()

    rank, world, device, distributed = setup_dist()
    cfg = dict(BACKBONES[a.backbone])
    for k, v in (("emb_dim", a.emb_dim), ("n_layers", a.n_layers), ("n_heads", a.n_heads)):
        if v is not None:
            cfg[k] = v
    assert cfg["emb_dim"] % cfg["n_heads"] == 0, "차원은 헤드 수로 나누어떨어져야 한다"
    name = f"d{cfg['emb_dim']}_L{cfg['n_layers']}_h{cfg['n_heads']}"   # 예: d384_L8_h4
    ctx = cfg["context_length"]
    n_chars = a.lm_chars if a.lm_chars > 0 else None
    tag = "full" if n_chars is None else f"{n_chars // 1000}k"
    out = Path(a.out) if a.out else ROOT / "data" / f"e8_backbone_{name}_{tag}.pth"
    cache_dir = a.cache_dir or a.out_dir
    log(rank, f"world_size={world} device={device} | 배치 rank당 {a.batch_size} × {world} = 전체 {a.batch_size * world}")

    tx, ty, tr_chars = build_split(a.data_dir, cache_dir, "train", n_chars, ctx, rank, distributed)
    vx, vy, va_chars = build_split(a.data_dir, cache_dir, "val", (n_chars // 5) if n_chars else None,
                                   ctx, rank, distributed)
    train_ds = TensorDataset(tx, ty)
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True,
                                 seed=a.seed, drop_last=True) if distributed else None
    g = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(train_ds, batch_size=a.batch_size, sampler=sampler,
                        shuffle=sampler is None, generator=None if sampler else g, drop_last=True)
    log(rank, f"train {tr_chars:,}자 → {len(tx):,}개 시퀀스, epoch당 {len(loader)} step | "
              f"val {va_chars:,}자 → {len(vx):,}개")

    random.seed(a.seed)
    torch.manual_seed(a.seed)                      # 모든 rank가 같은 초기 가중치로 시작 (DDP도 rank 0 값을 방송함)
    model = GPTModel(cfg).to(device)
    params = sum(p.numel() for p in model.parameters())
    ddp_model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None) if distributed else model
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=a.lr, weight_decay=LIGHT_TRAIN["weight_decay"])
    log(rank, f"{name}: 차원 {cfg['emb_dim']} · 블록 {cfg['n_layers']} · 헤드 {cfg['n_heads']} | 파라미터 {params:,}")

    run = None
    if rank == 0 and not a.no_wandb:
        try:
            import wandb
            run = wandb.init(project=os.environ.get("WANDB_PROJECT", "e8_pretrain"),
                             name=f"{name}_{tag}_gpu{world}",
                             config={**cfg, "world_size": world, "batch_per_rank": a.batch_size,
                                     "lr": a.lr, "train_chars": tr_chars, "patience": a.patience})
        except Exception as e:                      # W&B가 없거나 로그인 실패해도 학습은 계속
            print("W&B 끔:", e, flush=True)

    best, best_step, bad, step, epoch, hist = math.inf, 0, 0, 0, 0, []
    stop = False
    t0 = time.perf_counter()
    t_last, step_last = t0, 0
    while not stop:
        epoch += 1
        if sampler is not None:
            sampler.set_epoch(epoch)               # rank마다, epoch마다 다른 조각
        for x, y in loader:
            loss = calc_loss_batch(x, y, ddp_model, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()                         # DDP: 여기서 rank 간 기울기 평균(all_reduce)
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), LIGHT_TRAIN["grad_clip"])
            opt.step()
            step += 1
            if step % a.eval_every == 0 or step >= a.max_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                now = time.perf_counter()
                ms_step = (now - t_last) * 1000 / (step - step_last)
                v = eval_val(ddp_model, vx, vy, rank, world, device, distributed)
                improved = v < best - 1e-4
                if improved:
                    best, best_step, bad = v, step, 0
                    if rank == 0:
                        torch.save({"model_state_dict": model.state_dict(), "config": cfg}, out)
                else:
                    bad += 1
                hist.append({"step": step, "epoch": epoch, "train": round(loss.item(), 5),
                             "val": round(v, 5), "ms_step": round(ms_step, 1)})
                log(rank, f"  step {step} (ep {epoch}): train {loss.item():.4f} val {v:.4f} "
                          f"(best {best:.4f} @ {best_step}) {ms_step:.0f} ms/step"
                          + ("  ← 저장" if improved else ""))
                if run:
                    run.log({"train/loss": loss.item(), "val/loss": v, "val/best": best,
                             "time/ms_step": ms_step, "epoch": epoch}, step=step)
                stop = bad >= a.patience or step >= a.max_steps   # 모든 rank가 같은 v를 보므로 판단도 같다
                t_last, step_last = time.perf_counter(), step
                if stop:
                    break

    total = time.perf_counter() - t0
    if rank == 0:
        result = {"backbone": a.backbone, "name": name, "config": cfg, "params": params, "world_size": world,
                  "batch_per_rank": a.batch_size, "batch_total": a.batch_size * world, "lr": a.lr,
                  "train_chars": tr_chars, "train_seqs": len(tx), "steps_per_epoch": len(loader),
                  "best_val": round(best, 5), "best_step": best_step, "stopped_step": step,
                  "epochs_seen": round(step / len(loader), 2), "sec": round(total, 1),
                  "ckpt": str(out), "log": hist}
        Path(a.out_dir).mkdir(parents=True, exist_ok=True)
        jpath = Path(a.out_dir) / f"e8_pretrain_{name}_{tag}_gpu{world}.json"
        jpath.write_text(json.dumps(result, ensure_ascii=False, indent=1))
        print(f"== best val {best:.4f} @ step {best_step} (멈춤 {step}, {total / 60:.1f}분) → {out}", flush=True)
        print(f"기록: {jpath}", flush=True)
        if run:
            run.summary.update({"best_val": best, "best_step": best_step, "sec": total})
            run.finish()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
