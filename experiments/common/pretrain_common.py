# 사전 학습 실험 공통 코드: 데이터(token 캐시), 모델 만들기, 학습 루프, 결과 저장
# 모든 실험은 과제의 GPTModel(src/model.py)과 calc_loss_batch(src/train.py)를 그대로 쓴다.
# 실험마다 기준 설정(BASE)에서 한 가지만 바꾼다.
import sys, os, json, math, time, functools
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.model import GPTModel, generate_text_simple
from src.train import (calc_loss_batch, save_checkpoint, load_checkpoint,
                       text_to_token_ids, token_ids_to_text)
from src.bpe import BPETokenizer
from src.attention import MultiHeadAttention

TRAIN_CHARS, VAL_CHARS = 100_000, 20_000          # Day 6, PR #7과 같은 양
# Colab에서는 PRETRAIN_RES를 구글 드라이브 폴더로 지정해서, 런타임이 끊겨도 끝난 결과가 남게 한다
RES = os.environ.get("PRETRAIN_RES", os.path.join(ROOT, "experiments", "4_pretraining", "results", "light"))
os.makedirs(RES, exist_ok=True)
VOCAB = {"basic": ("data/nsmc_bpe_vocab_basic.json", 3000),
         "light": ("data/nsmc_bpe_vocab_light.json", 1000),
         "smoke": ("data/nsmc_bpe_vocab_smoke.json", 300)}
PROMPT = "이 영화는"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"     # Colab GPU면 cuda, 로컬이면 cpu

# 기준 설정: Light 설정 + LIGHT_TRAIN (context는 E5 결과로 정한다). Basic은 BASIC_BASE를 덮어쓴다.
BASE = dict(scale="light", T=64, stride=None, emb=128, heads=4, layers=2, drop=0.1,
            B=8, lr=3e-4, wd=0.1, clip=1.0, epochs=5, steps=None, seed=123,
            opt="adamw", momentum=0.0, causal=True, tie=False, train_tokens=None,
            save_states=False, tie_init=None)
# Basic: 사전 학습 텍스트 전체, vocab 3000, context 128, emb 192, 헤드 6, 블록 4, batch 16, 2 epoch (BASIC_CONFIG·BASIC_TRAIN)
BASIC_BASE = dict(scale="basic", T=128, emb=192, heads=6, layers=4, B=16, epochs=2)


def get_tokenizer(scale):
    return BPETokenizer().load(os.path.join(ROOT, VOCAB[scale][0]))


def get_tokens(scale):
    """10만 자 / 2만 자를 한 번만 encode해서 캐시한다 (10만 자 encode에 약 18초)."""
    path = os.path.join(RES, f"tokens_{scale}.pt")
    if os.path.exists(path):
        return torch.load(path)
    tok = get_tokenizer(scale)
    tr = open(os.path.join(ROOT, "data", "nsmc_lm_train.txt"), encoding="utf-8").read()[:TRAIN_CHARS]
    va = open(os.path.join(ROOT, "data", "nsmc_lm_val.txt"), encoding="utf-8").read()[:VAL_CHARS]
    d = {"train": tok.encode(tr), "val": tok.encode(va), "train_chars": len(tr), "val_chars": len(va)}
    torch.save(d, path)
    return d


def make_loader(ids, T, stride, B, shuffle, seed=0):
    """GPTDatasetV1과 같은 슬라이딩 윈도: input = ids[i:i+T], target = ids[i+1:i+T+1]."""
    starts = range(0, len(ids) - T, stride)
    X = torch.tensor([ids[i:i + T] for i in starts])
    Y = torch.tensor([ids[i + 1:i + T + 1] for i in starts])
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(X, Y), batch_size=B, shuffle=shuffle, drop_last=True, generator=g)


def build_model(c):
    cfg = {"vocab_size": VOCAB[c["scale"]][1], "context_length": c["T"], "emb_dim": c["emb"],
           "n_heads": c["heads"], "n_layers": c["layers"], "drop_rate": c["drop"], "qkv_bias": False}
    torch.manual_seed(c["seed"])
    model = GPTModel(cfg)
    if c["tie"]:                                     # 가중치 묶기: 출력 층이 토큰 임베딩 표를 같이 쓴다
        if c.get("tie_init") == "linear":            # 묶은 표를 출력 층(nn.Linear)의 작은 초기값으로 시작
            model.tok_emb.weight.data = model.out_head.weight.data.clone()
        model.out_head.weight = model.tok_emb.weight
    if not c["causal"]:                              # 코잘 마스크 끄기 (src는 고치지 않음)
        for blk in model.trf_blocks:
            blk.att.forward = functools.partial(MultiHeadAttention.forward, blk.att, causal_mask=False)
    return model.to(DEVICE)


def build_opt(model, c):
    if c["opt"] == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["wd"])
    return torch.optim.SGD(model.parameters(), lr=c["lr"], momentum=c["momentum"], weight_decay=c["wd"])


@torch.no_grad()
def eval_loss(model, loader, n=None):
    model.eval()
    tot, k = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if n is not None and i >= n:
            break
        tot += calc_loss_batch(x, y, model, DEVICE).item()
        k += 1
    model.train()
    return tot / max(k, 1)


def sample(model, scale, T, n=30):
    tok = get_tokenizer(scale)
    model.eval()
    idx = text_to_token_ids(PROMPT, tok).to(DEVICE)
    out = generate_text_simple(model, idx, n, T)
    model.train()
    return token_ids_to_text(out, tok)


def n_params(model):
    return sum(p.numel() for p in model.parameters())     # 묶인 가중치는 한 번만 센다


class Trainer:
    """train_model_simple과 같은 순서: zero_grad → loss → backward → clip → step."""

    def __init__(self, c, hist=None):
        self.c = c
        d = get_tokens(c["scale"])
        ids = d["train"][:c["train_tokens"]] if c["train_tokens"] else d["train"]
        stride = c["stride"] or c["T"]
        self.train_loader = make_loader(ids, c["T"], stride, c["B"], True, c["seed"])
        self.train_eval = make_loader(ids, c["T"], c["T"], 8, False)      # 고정된 train batch 10개로 평가
        self.val_loader = make_loader(d["val"], c["T"], c["T"], 8, False)
        self.hist = hist or {"step": [], "tokens": [], "epoch": [], "train": [], "val": [],
                             "batch_loss": [], "time": [], "events": []}
        self.step, self.tokens, self.t0 = 0, 0, time.time()
        self.meta = {"val_tokens_total": len(d["val"]), "val_chars": d["val_chars"],
                     "train_tokens_total": len(ids), "steps_per_epoch": len(self.train_loader)}

    def evaluate(self, model):
        h = self.hist
        h["step"].append(self.step); h["tokens"].append(self.tokens)
        h["epoch"].append(self.step / self.meta["steps_per_epoch"])
        h["train"].append(eval_loss(model, self.train_eval, 10))
        h["val"].append(eval_loss(model, self.val_loader))
        h["time"].append(time.time() - self.t0)

    def run(self, model, opt, max_steps, eval_every):
        c = self.c
        model.train()
        if not self.hist["step"]:
            self.evaluate(model)
        done = 0
        while done < max_steps:
            for x, y in self.train_loader:
                opt.zero_grad()
                loss = calc_loss_batch(x, y, model, DEVICE)
                loss.backward()
                if c["clip"]:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=c["clip"])
                opt.step()
                self.step += 1; done += 1; self.tokens += x.numel()
                self.hist["batch_loss"].append(loss.item())
                if self.step % eval_every == 0:
                    self.evaluate(model)
                if done >= max_steps:
                    break
        if self.hist["step"][-1] != self.step:
            self.evaluate(model)


def total_steps(c, tr):
    return c["steps"] or c["epochs"] * tr.meta["steps_per_epoch"]


def group_change(model, init):
    """부품별로 가중치가 처음보다 얼마나 바뀌었나: ||w_끝 - w_처음|| / ||w_처음||."""
    groups = {}
    for name, p in model.state_dict().items():
        if name.endswith("mask"):
            continue
        g = name.split(".")[0] if not name.startswith("trf_blocks") else "trf_blocks"
        d, w = groups.setdefault(g, [0.0, 0.0])
        groups[g] = [d + ((p - init[name]) ** 2).sum().item(), w + (init[name] ** 2).sum().item()]
    return {g: math.sqrt(d) / math.sqrt(w) for g, (d, w) in groups.items()}


def run_job(name, c):
    """한 실험 조건을 학습하고 PRETRAIN_RES/{name}.json (기본 experiments/4_pretraining/results/light)에 저장한다."""
    if DEVICE == "cpu":
        torch.set_num_threads(2)
    c = {**BASE, **c}
    tr = Trainer(c)
    model = build_model(c)
    opt = build_opt(model, c)
    init = {k: v.clone() for k, v in model.state_dict().items()}
    if c["save_states"]:
        torch.save({k: v.cpu() for k, v in init.items()}, os.path.join(RES, f"{name}_init.pt"))
    steps = total_steps(c, tr)
    tr.run(model, opt, steps, eval_every=max(10, steps // 40))
    out = {"name": name, "config": c, "params": n_params(model), **tr.meta, **tr.hist,
           "sample": sample(model, c["scale"], c["T"]), "change": group_change(model, init),
           "emb_row_change": (model.tok_emb.weight.detach() - init["tok_emb.weight"]).norm(dim=1).tolist()}
    if c["save_states"]:
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(RES, f"{name}_final.pt"))
    json.dump(out, open(os.path.join(RES, f"{name}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    return name, tr.hist["val"][-1], time.time() - tr.t0


def run_resume_job(name, c):
    """S: 기준 epoch의 2배 연속 학습 vs 기준 epoch 후 체크포인트에서 이어서 같은 epoch만큼
       (옵티마이저 상태를 불러옴 / 새 AdamW로 시작)."""
    if DEVICE == "cpu":
        torch.set_num_threads(2)
    c = {**BASE, **c}
    ck = os.path.join(RES, f"{name}_ckpt.pth")
    results = {}
    # 1) 앞 절반: 한 번만 학습하고 체크포인트를 저장한다
    tr = Trainer(c)
    model = build_model(c); opt = build_opt(model, c)
    half = c["epochs"] * tr.meta["steps_per_epoch"]       # 앞 절반 = 기준 epoch 수 (Light 5, Basic 2)
    ev = max(10, half // 20)
    tr.run(model, opt, half, ev)
    save_checkpoint(model, opt, ck)
    first = json.loads(json.dumps(tr.hist))
    # 2) 연속: 같은 model, 같은 optimizer로 같은 만큼 더
    tr.run(model, opt, half, ev)
    results["continuous"] = tr.hist
    # 3) 이어서 학습 (모델 + 옵티마이저 상태 불러옴), 4) 모델만 불러오고 새 AdamW
    for key, load_opt in [("resume_with_opt", True), ("resume_new_opt", False)]:
        t2 = Trainer(c, hist=json.loads(json.dumps(first)))
        t2.step, t2.tokens = first["step"][-1], first["tokens"][-1]
        m2 = build_model(c); o2 = build_opt(m2, c)
        load_checkpoint(m2, o2 if load_opt else None, ck, DEVICE)
        t2.run(m2, o2, half, ev)
        results[key] = t2.hist
    out = {"name": name, "config": c, "resume_step": half, "runs": results, **tr.meta}
    json.dump(out, open(os.path.join(RES, f"{name}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    os.remove(ck)
    return name, results["resume_new_opt"]["val"][-1], time.time() - tr.t0


def load(name):
    return json.load(open(os.path.join(RES, f"{name}.json"), encoding="utf-8"))
