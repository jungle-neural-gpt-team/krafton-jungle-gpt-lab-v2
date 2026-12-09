# 트랜스포머 블록 실험 공통 코드: 데이터, 부품을 바꿀 수 있는 블록, 실험용 작은 GPT, 학습 루프
# 실험마다 "블록의 한 가지"만 바꾸고 나머지(데이터, 설정, seed, step 수)는 같게 둔다.
# GPTModel.forward는 Day 7 범위라서, 실험용 모델(ExpGPT)을 여기서 따로 만든다.
import sys, os, math
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
import torch
from torch import nn
from src.bpe import BPETokenizer
from src.dataset import create_dataloader_v1
from src.configs import LIGHT_CONFIG, LIGHT_TRAIN
from src.attention import MultiHeadAttention
from src.model import LayerNorm, GELU, FeedForward

CFG = dict(LIGHT_CONFIG)          # vocab 1000, context 64, emb 128, heads 4, drop 0.1
TRAIN_CHARS, VAL_CHARS = 100_000, 20_000
torch.set_num_threads(max(1, os.cpu_count() // 2))
import matplotlib
from matplotlib.ticker import FuncFormatter


def plain_log(ax):
    """로그 축 눈금을 10^-1 대신 0.1처럼 적는다 (한글 폰트에 수학 마이너스 기호가 없어서 깨짐)."""
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    # 보조 눈금은 2와 5 배수만 적는다 (모든 칸에 적으면 글자가 겹침)
    ax.yaxis.set_minor_formatter(FuncFormatter(
        lambda v, _: f"{v:g}" if v > 0 and round(v / 10 ** math.floor(math.log10(v))) in (2, 5) else ""))


def get_loaders(batch_size=LIGHT_TRAIN["batch_size"], seed=123):
    tok = BPETokenizer().load(os.path.join(ROOT, "data", "nsmc_bpe_vocab_light.json"))
    tr = open(os.path.join(ROOT, "data", "nsmc_lm_train.txt"), encoding="utf-8").read()[:TRAIN_CHARS]
    va = open(os.path.join(ROOT, "data", "nsmc_lm_val.txt"), encoding="utf-8").read()[:VAL_CHARS]
    T = CFG["context_length"]
    torch.manual_seed(seed)
    train = create_dataloader_v1(tr, tok, batch_size, T, T, shuffle=True, drop_last=True)
    val = create_dataloader_v1(va, tok, batch_size, T, T, shuffle=False, drop_last=True)
    return train, val


class Identity(nn.Module):
    def forward(self, x):
        return x


class VariantBlock(nn.Module):
    """TransformerBlock과 같은 부품에서 한 가지만 바꿀 수 있는 블록.

    ln:       "pre" (과제 구조) | "post" | "none"
    shortcut: True | False
    act:      "gelu" | "relu"
    use_ff:   True | False
    order:    "af" (어텐션 → FF, 과제 구조) | "fa" (FF → 어텐션)
    """

    def __init__(self, cfg, ln="pre", shortcut=True, act="gelu", use_ff=True, order="af"):
        super().__init__()
        C = cfg["emb_dim"]
        self.att = MultiHeadAttention(C, C, cfg["context_length"], cfg["drop_rate"],
                                      cfg["n_heads"], cfg["qkv_bias"])
        self.ff = FeedForward(cfg)                  # Linear(C,4C) → GELU → Linear(4C,C)
        if act == "relu":
            self.ff.layers[1] = nn.ReLU()           # 가운데 활성화 함수만 교체
        self.use_ff = use_ff
        if not use_ff:
            self.ff = None
        self.norm1 = LayerNorm(C) if ln != "none" else Identity()
        self.norm2 = LayerNorm(C) if ln != "none" else Identity()
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])
        self.ln, self.shortcut, self.order = ln, shortcut, order

    def _path(self, x, part, norm):
        if self.ln == "post":                       # x = norm(x + drop(part(x)))
            out = self.drop_shortcut(part(x))
            return norm(x + out) if self.shortcut else norm(out)
        out = self.drop_shortcut(part(norm(x)))     # pre / none: x = x + drop(part(norm(x)))
        return x + out if self.shortcut else out

    def forward(self, x):
        paths = [(self.att, self.norm1), (self.ff, self.norm2)]
        if self.order == "fa":
            paths = [(self.ff, self.norm1), (self.att, self.norm2)]
        for part, norm in paths:
            if part is None:
                continue
            x = self._path(x, part, norm)
        return x


class ExpGPT(nn.Module):
    """실험용 GPT: 임베딩 → 블록 n개 → final_norm → out_head (GPTModel과 같은 흐름)."""

    def __init__(self, cfg, n_layers, final_norm=True, **block_kw):
        super().__init__()
        C, V, T = cfg["emb_dim"], cfg["vocab_size"], cfg["context_length"]
        self.tok_emb = nn.Embedding(V, C)
        self.pos_emb = nn.Embedding(T, C)
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.blocks = nn.ModuleList([VariantBlock(cfg, **block_kw) for _ in range(n_layers)])
        self.final_norm = LayerNorm(C) if final_norm else Identity()
        self.out_head = nn.Linear(C, V, bias=False)

    def forward(self, idx, return_hidden=False):
        B, T = idx.shape
        x = self.drop_emb(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
        hidden = []
        for blk in self.blocks:
            x = blk(x)                                # (B, T, C) 그대로
            hidden.append(x)
        logits = self.out_head(self.final_norm(x))    # (B, T, V)
        return (logits, hidden) if return_hidden else logits


def loss_fn(model, x, y):
    logits = model(x)
    return nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())


@torch.no_grad()
def eval_loss(model, loader, n_batches=10):
    model.eval()
    losses = []
    for i, (x, y) in enumerate(loader):
        if i >= n_batches:
            break
        losses.append(loss_fn(model, x, y).item())
    model.train()
    return sum(losses) / len(losses)


def block_grad_norms(model):
    """블록마다 파라미터 기울기의 L2 크기 (입력 쪽 블록 1부터)."""
    out = []
    for blk in model.blocks:
        sq = sum((p.grad.detach() ** 2).sum().item() for p in blk.parameters() if p.grad is not None)
        out.append(math.sqrt(sq))
    return out


def train(model, train_loader, val_loader, steps, lr=LIGHT_TRAIN["learning_rate"],
          eval_every=50, grad_clip=None, on_step=None):
    """steps번 학습. 기록: train loss(매 step), val loss(eval_every마다), 블록별 grad 크기(매 step, 자르기 전)."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=LIGHT_TRAIN["weight_decay"])
    hist = {"step": [], "train": [], "val_step": [], "val": [], "grad": []}
    step = 0
    model.train()
    while step < steps:
        for x, y in train_loader:
            opt.zero_grad()
            loss = loss_fn(model, x, y)
            loss.backward()
            hist["grad"].append(block_grad_norms(model))
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            hist["step"].append(step)
            hist["train"].append(loss.item() if math.isfinite(loss.item()) else float("nan"))
            if on_step:
                on_step(model, step)
            step += 1
            if step % eval_every == 0 or step == steps:
                hist["val_step"].append(step)
                hist["val"].append(eval_loss(model, val_loader))
            if step >= steps:
                break
    return hist


@torch.no_grad()
def attn_peak(model, xb, t_min=32):
    """블록마다 '어텐션 가중치 중 가장 큰 값'의 평균.
    위치 t_min 이상의 토큰만 본다 (앞쪽 토큰은 볼 수 있는 토큰이 적어서 원래 값이 크다).
    토큰 33개 이상을 고르게 보면 약 0.03, 한 토큰에만 몰리면 1에 가깝다."""
    model.eval()
    B, T = xb.shape
    x = model.drop_emb(model.tok_emb(xb) + model.pos_emb(torch.arange(T)))
    out = []
    for blk in model.blocks:
        inp = x if blk.ln == "post" else blk.norm1(x)
        _, w = blk.att(inp, return_attention_weights=True)       # (B, H, T, T)
        out.append(w[:, :, t_min:, :].max(dim=-1).values.mean().item())
        x = blk(x)
    model.train()
    return out


def smooth(v, k=20):
    out, s = [], 0.0
    for i, a in enumerate(v):
        s += a
        if i >= k:
            s -= v[i - k]
        out.append(s / min(i + 1, k))
    return out


def setup_plot():
    """한글 폰트 설정 후 pyplot을 돌려준다. 그래프는 한 장에 한 가지만 그린다."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def save(fig, name):
    fig.tight_layout()
    name = os.path.join(ROOT, "experiments", "3_transformer_block", "plots", name)   # 트랜스포머 블록 실험 그래프 폴더
    fig.savefig(name, dpi=120)
    print("saved", name, flush=True)
