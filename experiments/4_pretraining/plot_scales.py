# 과제 규모별(Smoke, Light, Basic) 사전 학습 loss 곡선 한 장: plots/scale_loss_curves.png, 숫자는 results/scale_summary.txt
# Smoke는 과제 설정(SMOKE_CONFIG, SMOKE_TRAIN, 5,000자) 그대로 여기서 학습한다(CPU 약 2초).
# Light·Basic·최종 파운데이션 모델은 이미 학습한 결과(json)를 읽는다.
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "src"))
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
from utils import set_seed, count_parameters
from configs import SMOKE_CONFIG, SMOKE_TRAIN, SMOKE_DATA
from model import GPTModel
from train import train_model_simple
from dataset import create_dataloader_v1
from bpe import BPETokenizer

os.chdir(ROOT)
lines = []
def log(s=""):
    print(s); lines.append(s)

# 1) Smoke: 노트북 Day 7 검증 3 셀과 같은 조건 (곡선을 그리려고 평가만 5 step마다 한다. 학습 자체는 같다)
corpus = open("data/nsmc_lm_train.txt", encoding="utf-8").read()
val_corpus = open("data/nsmc_lm_val.txt", encoding="utf-8").read()
tok = BPETokenizer(vocab_size=300).load(SMOKE_DATA["vocab_path"])
ctx = SMOKE_CONFIG["context_length"]
tr = create_dataloader_v1(corpus[:SMOKE_DATA["chars"]], tok, batch_size=SMOKE_TRAIN["batch_size"],
                          max_length=ctx, stride=ctx, drop_last=True, shuffle=True)
va = create_dataloader_v1(val_corpus[:SMOKE_DATA["chars"] // 5], tok, batch_size=SMOKE_TRAIN["batch_size"],
                          max_length=ctx, stride=ctx, drop_last=False, shuffle=False)
set_seed(42)
sm = GPTModel(SMOKE_CONFIG)
opt = torch.optim.AdamW(sm.parameters(), lr=SMOKE_TRAIN["learning_rate"], weight_decay=SMOKE_TRAIN["weight_decay"])
tr_l, va_l, seen = train_model_simple(sm, tr, va, opt, "cpu", num_epochs=SMOKE_TRAIN["num_epochs"], eval_freq=5,
                                      eval_iter=SMOKE_TRAIN["eval_iter"], start_context="이 영화는", tokenizer=tok,
                                      grad_clip=SMOKE_TRAIN["grad_clip"])
smoke = {"step": [i * 5 for i in range(len(tr_l))], "train": tr_l, "val": va_l,
         "params": count_parameters(sm), "steps": len(tr) * SMOKE_TRAIN["num_epochs"]}

def load(p):
    return json.load(open(os.path.join(HERE, "results", p), encoding="utf-8"))
light = load("light/e5_T64.json"); basic = load("basic/basic_base.json"); best = load("basic/best_A_drop0.4_epochs30.json")

runs = [("Smoke (어휘 300, context 32)", smoke, 300, smoke["params"], smoke["steps"]),
        ("Light (어휘 1,000, context 64)", light, 1000, light["params"], light["steps_per_epoch"] * 5),
        ("Basic (어휘 3,000, context 128)", basic, 3000, basic["params"], basic["steps_per_epoch"] * 2),
        ("최종 파운데이션 모델 (Basic 데이터, emb 288)", best, 3000, best["params"], best["step"][-1])]

fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
for ax, (title, r, V, P, S) in zip(axes, runs):
    ax.plot(r["step"], r["train"], color="#2a78c8", lw=1.8, label="train loss")
    ax.plot(r["step"], r["val"], color="#e06a1b", lw=1.8, label="val loss")
    ax.axhline(math.log(V), color="gray", ls=":", lw=1.2, label=f"ln({V:,}) = {math.log(V):.2f}")
    ax.set_title(f"{title}\n파라미터 {P:,}개, {S:,} step", fontsize=11)
    ax.set_xlabel("step"); ax.grid(alpha=0.3)
    ax.legend(fontsize=9, frameon=False)
    log(f"{title}: 파라미터 {P:,}, step {S:,}, train {r['train'][0]:.3f} -> {r['train'][-1]:.3f}, "
        f"val {r['val'][0]:.3f} -> {r['val'][-1]:.3f} (가장 낮은 val {min(r['val']):.3f}), ln(V) {math.log(V):.3f}")
axes[0].set_ylabel("loss (token 1개당)")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "plots", "scale_loss_curves.png"), dpi=120)
open(os.path.join(HERE, "results", "scale_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
