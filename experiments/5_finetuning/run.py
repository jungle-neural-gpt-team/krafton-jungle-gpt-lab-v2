# 미세 튜닝 실험 공용 실행기: 기준 설정에서 한 가지만 바꿔서 감성 분류를 학습한다.
#   기준: 개선한 파운데이션 모델(best_A_drop0.4_epochs30.pt)에서 시작, 마지막 블록 + final_norm + head 학습(교재 6.5),
#         마지막 유효 token으로 분류, 훈련 리뷰 1만 개, batch 16, AdamW lr 5e-5, 3 epoch
#   python experiments/5_finetuning/run.py NAME seed key=val ...
#     scope=head|last|full|blkK     학습 범위 (head만 / 마지막 블록+norm+head / 전체 / K번째 블록 하나+norm+head, K는 0부터)
#     init=pre|random               시작 가중치 (파운데이션 모델 / 무작위)
#     pool=valid|book               분류에 쓰는 위치 (마지막 유효 token / 교재의 [:, -1, :])
#     n_train=20000                 훈련 리뷰 수
#     found=PATH                    파운데이션 모델 체크포인트
#     eval_every=0                  평가 간격(step). 0이면 리뷰 1만 개 기준 간격(약 104 step)
#   GPU가 있으면(Colab) GPU에서 학습한다.
#   예) python experiments/5_finetuning/run.py full 123 scope=full
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from finetune_common import (RES, FOUNDATION, get_sentiment_tokens, make_loaders, n_trainable,
                         prepare_for_classification)
from pretrain_common import build_model, BASE as D7_BASE, BASIC_BASE
from src.finetune import last_token_logits

BASE = dict(scope="last", init="pre", pool="valid", n_train=10000, n_val=2000, n_test=10000,
            batch=16, lr=5e-5, wd=0.1, epochs=3, drop=0.1, evals_per_epoch=6, eval_batches=20,
            found=FOUNDATION, save=0, eval_every=0)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse(args):
    c = dict(BASE)
    for a in args:
        k, v = a.split("=", 1)
        c[k] = type(BASE[k])(v) if not isinstance(BASE[k], str) else v
    return c


def load_backbone(c, seed):
    path = c["found"]
    if not os.path.exists(path):                     # 폴더를 옮기기 전에 저장한 분류 모델은 옛 경로를 갖고 있다 → 같은 파일 이름을 새 폴더에서 찾는다
        path = os.path.join(os.path.dirname(FOUNDATION), os.path.basename(path.replace("\\", "/")))
    saved = torch.load(path, map_location="cpu")
    if "config" not in saved:                        # Colab의 basic_base_final.pt: state_dict만 저장, 설정은 Basic 기준
        saved = {"config": {**D7_BASE, **BASIC_BASE}, "model_state_dict": saved}
    mc = dict(saved["config"])
    mc["drop"] = c["drop"]
    mc["seed"] = seed
    model = build_model(mc).cpu()                    # build_model은 seed로 무작위 초기화한다
    if c["init"] == "pre":
        model.load_state_dict(saved["model_state_dict"])
    return model


def build(c, seed):
    model = load_backbone(c, seed)
    torch.manual_seed(seed)                          # 새 head 초기값을 조건끼리 같게
    model = prepare_for_classification(model, num_classes=2)
    if c["scope"] == "full":
        for p in model.parameters():
            p.requires_grad = True
    elif c["scope"] == "head":                       # head만: 마지막 블록과 final_norm도 다시 얼린다
        for p in model.parameters():
            p.requires_grad = False
        for p in model.out_head.parameters():
            p.requires_grad = True
    elif c["scope"].startswith("blk"):               # blkK: K번째 블록(0부터 셈) 하나만 + norm + head
        for p in model.trf_blocks[-1].parameters():
            p.requires_grad = False
        for p in model.trf_blocks[int(c["scope"][3:])].parameters():
            p.requires_grad = True
    elif c["scope"].startswith("last") and c["scope"] != "last":   # lastK: 마지막 K개 블록 + norm + head
        for blk in model.trf_blocks[-int(c["scope"][4:]):]:
            for p in blk.parameters():
                p.requires_grad = True
    return model


def logits_of(model, x, c):
    if c["pool"] == "book":
        return model(x)[:, -1, :]                    # 교재 방식: 맨 끝 위치 (짧은 리뷰는 pad 자리)
    return last_token_logits(model, x, 0)            # 우리 TODO 2


def evaluate(model, loader, c, n_batches=None):
    model.eval()
    loss, correct, n, b = 0.0, 0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if n_batches is not None and b >= n_batches:
                break
            lg = logits_of(model, x, c)
            loss += F.cross_entropy(lg, y, reduction="sum").item()
            correct += (lg.argmax(-1) == y).sum().item()
            n += len(y); b += 1
    model.train()
    return loss / max(n, 1), correct / max(n, 1)


def run(name, seed, c):
    torch.set_num_threads(int(os.environ.get("THREADS", 2)))
    d = get_sentiment_tokens()
    # 교재 방식은 모든 리뷰를 128까지 pad해야 [:, -1, :]가 교재와 같은 뜻이 된다 (배치별로 자르지 않음)
    tr, va, te = make_loaders(d, c["n_train"], c["n_val"], c["n_test"], batch=c["batch"], seed=seed,
                              trim=(c["pool"] != "book"))
    model = build(c, seed).to(DEVICE)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=c["lr"], weight_decay=c["wd"])
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[{name} s{seed}] 학습 파라미터 {n_trainable(model):,} / 전체 {total_params:,} | 1 epoch {len(tr)} step", flush=True)
    hist = {k: [] for k in ("step", "epoch", "time", "train_loss", "val_loss", "train_acc", "val_acc")}

    def log(step, t):
        trl, tra = evaluate(model, tr, c, c["eval_batches"])
        val, vaa = evaluate(model, va, c)
        for k, v in [("step", step), ("epoch", step / len(tr)), ("time", t),
                     ("train_loss", trl), ("val_loss", val), ("train_acc", tra), ("val_acc", vaa)]:
            hist[k].append(v)
        print(f"  epoch {step / len(tr):4.2f} | train loss {trl:.3f} acc {tra:.3f} | "
              f"val loss {val:.3f} acc {vaa:.3f} | {t:.0f}s", flush=True)

    every = c["eval_every"] or max(1, 625 // c["evals_per_epoch"])   # 평가 간격은 step 기준으로 고정 (리뷰 1만 개 1 epoch = 625 step)
    step, t0 = 0, time.time()
    log(0, 0.0)
    model.train()
    for _ in range(c["epochs"]):
        for x, y in tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            F.cross_entropy(logits_of(model, x, c), y).backward()
            opt.step()
            step += 1
            if step % every == 0:
                log(step, time.time() - t0)
    train_time = time.time() - t0
    test_loss, test_acc = evaluate(model, te, c)
    print(f"[{name} s{seed}] test acc {test_acc:.4f} | 학습 {train_time:.0f}s", flush=True)
    out = dict(name=name, seed=seed, cfg={k: v for k, v in c.items()}, trainable=n_trainable(model),
               total=total_params, steps_per_epoch=len(tr), train_time=train_time,
               test_loss=test_loss, test_acc=test_acc, hist=hist)
    with open(os.path.join(RES, f"{name}_s{seed}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    if c["save"]:
        torch.save({"cfg": c, "model_state_dict": model.state_dict()}, os.path.join(RES, f"clf_{name}_s{seed}.pt"))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), parse(sys.argv[3:]))
