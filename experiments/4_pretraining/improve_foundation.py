# 사전 학습 모델 개선: 사전 학습 실험에서 좋았던 방향을 합쳐서 오래 학습한다 (Colab GPU용)
#   - emb_dim을 키우고, 학습률을 키우고, epoch을 늘린다 (E7, L, E2 결과)
#   - 학습률: 처음 warmup step 동안 0 → 최대로 올리고, 그 뒤 cosine으로 최대의 10%까지 줄인다 (교재 부록 D)
#   - val loss가 가장 낮았던 때의 가중치를 따로 저장한다 (과적합이 시작돼도 가장 좋은 모델이 남음)
#   python experiments/4_pretraining/improve_foundation.py run A     # 후보 A 학습
#   python experiments/4_pretraining/improve_foundation.py run B     # 후보 B 학습
#   python experiments/4_pretraining/improve_foundation.py run A drop=0.3 epochs=10   # 후보 A에서 값 바꿔 학습 (이름: A_drop0.3_epochs10)
#   python experiments/4_pretraining/improve_foundation.py gen A "이 영화는"   # 저장한 최고 가중치로 문장 생성
#   python experiments/4_pretraining/improve_foundation.py test      # 코드 확인용 아주 짧은 실행
import sys, os, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
os.environ.setdefault("PRETRAIN_RES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "basic"))  # Basic 결과 폴더
from pretrain_common import (RES, BASE, BASIC_BASE, DEVICE, get_tokens, get_tokenizer, make_loader,
                         build_model, eval_loss, n_params, calc_loss_batch)
from src.model import generate_text_simple
from src.train import text_to_token_ids, token_ids_to_text

CANDIDATES = {
    # A: 기준(Basic)에서 emb_dim 192 → 288, lr 3e-4 → 1e-3, 2 → 20 epoch
    "A": dict(emb=288, heads=6, layers=4, drop=0.1, lr=1e-3, epochs=20),
    # B: 더 큰 모델 (emb_dim 384, 블록 6개). 데이터에 비해 커서 과적합이 빨리 올 수 있음
    "B": dict(emb=384, heads=6, layers=6, drop=0.1, lr=6e-4, epochs=20),
}
WARMUP_FRAC, MIN_LR_FRAC = 0.05, 0.1
PROMPTS = ["이 영화는", "배우들 연기가", "진짜 최악", "시간 가는 줄", "아이들이 좋아할"]


def lr_at(step, total, peak):
    warm = max(100, int(total * WARMUP_FRAC))
    if step < warm:
        return peak * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return peak * (MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def generate(model, tok, prompt, T, n=40, temperature=0.0, top_k=None, seed=123):
    model.eval()
    idx = text_to_token_ids(prompt, tok).to(DEVICE)
    if temperature == 0:
        idx = generate_text_simple(model, idx, n, T)
    else:
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        for _ in range(n):
            logits = model(idx[:, -T:])[:, -1, :] / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, -1:]] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=g)
            idx = torch.cat([idx, nxt], dim=1)
    return token_ids_to_text(idx, tok)


def config_of(name):
    """'A' 또는 'A_drop0.3_epochs10'처럼 후보 이름 뒤에 바꿀 값을 붙인 이름."""
    base, *changes = name.split("_")
    c = {**BASE, **BASIC_BASE, **CANDIDATES[base]}
    for ch in changes:
        k = ch.rstrip("0123456789.e-")
        v = ch[len(k):]
        c[k] = int(v) if v.isdigit() else float(v)
    return c


def run(name, max_steps=None):
    c = config_of(name)
    d = get_tokens("basic")
    T, B = c["T"], c["B"]
    train_loader = make_loader(d["train"], T, T, B, True, c["seed"])
    val_loader = make_loader(d["val"], T, T, 8, False)
    train_eval = make_loader(d["train"], T, T, 8, False)
    model = build_model(c)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    total = max_steps or c["epochs"] * len(train_loader)
    eval_every = max(10, len(train_loader) // 2)                  # 반 epoch마다 평가
    print(f"[{name}] device {DEVICE} | 파라미터 {n_params(model):,} | 총 {total} step | 1 epoch {len(train_loader)} step", flush=True)
    hist = {"step": [], "epoch": [], "lr": [], "train": [], "val": [], "time": []}
    best, step, t0 = float("inf"), 0, time.time()
    ckpt = os.path.join(RES, f"best_{name}.pt")
    model.train()
    while step < total:
        for x, y in train_loader:
            for gq in opt.param_groups:
                gq["lr"] = lr_at(step, total, c["lr"])
            opt.zero_grad()
            loss = calc_loss_batch(x, y, model, DEVICE)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=c["clip"])
            opt.step()
            step += 1
            if step % eval_every == 0 or step == total:
                tr, va = eval_loss(model, train_eval, 10), eval_loss(model, val_loader)
                for k, v in [("step", step), ("epoch", step / len(train_loader)), ("lr", opt.param_groups[0]["lr"]),
                             ("train", tr), ("val", va), ("time", time.time() - t0)]:
                    hist[k].append(v)
                mark = ""
                if va < best:
                    best = va
                    torch.save({"config": c, "step": step, "val": va,
                                "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, ckpt)
                    mark = "  * 최고 저장"
                print(f"  epoch {step / len(train_loader):5.1f} | lr {opt.param_groups[0]['lr']:.2e} | "
                      f"train {tr:.3f} | val {va:.3f}{mark} | {time.time() - t0:.0f}초", flush=True)
            if step >= total:
                break
    # 최고 가중치로 문장 생성
    saved = torch.load(ckpt, map_location=DEVICE)
    model.load_state_dict(saved["model_state_dict"])
    tok = get_tokenizer("basic")
    samples = {p: {"greedy": generate(model, tok, p, T),
                   "sample": generate(model, tok, p, T, temperature=0.7, top_k=40, seed=123 + i)}
               for i, p in enumerate(PROMPTS)}
    out = {"name": f"best_{name}", "config": c, "params": n_params(model), "best_val": best,
           "best_step": saved["step"], **hist, "samples": samples}
    json.dump(out, open(os.path.join(RES, f"best_{name}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[{name}] 최고 val {best:.3f} (step {saved['step']}, epoch {saved['step'] / len(train_loader):.1f})", flush=True)
    for p, s in samples.items():
        print(f"  [항상 1등] {s['greedy']!r}\n  [뽑기 T=0.7, top-k 40] {s['sample']!r}", flush=True)


def gen(name, prompts):
    saved = torch.load(os.path.join(RES, f"best_{name}.pt"), map_location=DEVICE)
    # 이름에 바꾼 값이 있으면 config에 이미 저장되어 있음
    model = build_model(saved["config"])
    model.load_state_dict(saved["model_state_dict"])
    tok = get_tokenizer("basic")
    for i, p in enumerate(prompts):
        print(f"[{p}]\n  [항상 1등] {generate(model, tok, p, saved['config']['T'])!r}\n"
              f"  [뽑기 T=0.7, top-k 40] {generate(model, tok, p, saved['config']['T'], temperature=0.7, top_k=40, seed=123 + i)!r}")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "run":
        run("_".join([sys.argv[2]] + [a.replace("=", "") for a in sys.argv[3:]]))
    elif what == "gen":
        gen(sys.argv[2], sys.argv[3:] or PROMPTS)
    elif what == "test":
        CANDIDATES["T"] = dict(emb=96, heads=6, layers=2, drop=0.1, lr=1e-3, epochs=1)
        run("T_drop0.3_epochs2", max_steps=30)
        gen("T_drop0.3_epochs2", ["이 영화는"])
