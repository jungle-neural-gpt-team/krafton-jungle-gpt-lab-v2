# E5 · batch_size 실험 (지금 측정 가능한 데이터·임베딩·출력층 부분, Day 3 범위)
# 설계: PR #4 experiments_design.md E5 (후보 16 / 32 / 64) + 과제 Light 기본값 8을 기준으로 추가
# 고정: vocab 1000 (E1), max_length 128 (E2), stride 128 (E3), emb_dim 128 (E4)
# 전체 모델의 처리량·메모리·loss(수렴)는 모델이 완성되는 Day 7에 측정한다.
import sys, os, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import torch
from torch import nn
from src.bpe import BPETokenizer
from src.dataset import GPTDatasetV1
from torch.utils.data import DataLoader

VOCAB, MAX_LENGTH, STRIDE, EMB_DIM = 1000, 128, 128, 128
BATCHES = [8, 16, 32, 64]

tok = BPETokenizer().load(os.path.join(ROOT, "data", "nsmc_bpe_vocab_light.json"))
raw = open(os.path.join(ROOT, "data", "nsmc_lm_train.txt"), encoding="utf-8").read()[:100_000]
dataset = GPTDatasetV1(raw, tok, max_length=MAX_LENGTH, stride=STRIDE)   # 한 번만 만들어 재사용
print(f"학습 샘플 {len(dataset)}개 (max_length {MAX_LENGTH}, stride {STRIDE})\n")

torch.manual_seed(123)
tok_emb = nn.Embedding(VOCAB, EMB_DIM)
pos_emb = nn.Embedding(MAX_LENGTH, EMB_DIM)
out_head = nn.Linear(EMB_DIM, VOCAB, bias=False)

rows = []
for B in BATCHES:
    loader = DataLoader(dataset, batch_size=B, shuffle=False, drop_last=True)   # create_dataloader_v1과 같은 설정
    steps = len(loader)                                   # 1 epoch당 가중치 업데이트 횟수
    dropped = len(dataset) - steps * B                    # drop_last로 버려지는 샘플
    x_mb = B * MAX_LENGTH * EMB_DIM * 4 / 1024**2         # 입력 임베딩 (B, T, C)
    logit_mb = B * MAX_LENGTH * VOCAB * 4 / 1024**2       # logits (B, T, vocab)
    with torch.no_grad():
        start = time.time()
        for _ in range(5):
            for idx, _ in loader:
                logits = out_head(tok_emb(idx) + pos_emb(torch.arange(MAX_LENGTH)))
        sec = (time.time() - start) / 5
    speed = steps * B / sec                               # 초당 처리 샘플 수 (임베딩 + 출력층 기준)
    rows.append((B, steps, dropped, x_mb, logit_mb, speed))
    print(f"batch {B:>2} | 1 epoch step {steps:>3}번 | 버려지는 샘플 {dropped} | "
          f"1 batch 메모리: 입력 임베딩 {x_mb:.2f}MB + logits {logit_mb:.2f}MB | 처리량 {speed:,.0f} 샘플/초")

# ---------------- 그래프 ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
labels = [str(r[0]) for r in rows]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
vals = [r[1] for r in rows]
bars = axes[0].bar(labels, vals, color="tab:blue")
for b, v in zip(bars, vals):
    axes[0].text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v}", ha="center")
axes[0].set_title("1 epoch당 업데이트(step) 수")
axes[0].set_ylabel("step")

xm = [r[3] for r in rows]; lm = [r[4] for r in rows]
axes[1].bar(labels, xm, label="입력 임베딩 (B, T, C)", color="tab:green")
axes[1].bar(labels, lm, bottom=xm, label="logits (B, T, vocab)", color="tab:orange")
for i, r in enumerate(rows):
    axes[1].text(i, r[3] + r[4], f"{r[3] + r[4]:.1f}MB", ha="center", va="bottom")
axes[1].set_title("1 batch 메모리 (임베딩 + 출력층 텐서)")
axes[1].set_ylabel("MB")
axes[1].legend()

vals = [r[5] for r in rows]
bars = axes[2].bar(labels, vals, color="tab:gray")
for b, v in zip(bars, vals):
    axes[2].text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:,.0f}", ha="center")
axes[2].set_title("처리량 (임베딩 + 출력층, CPU)")
axes[2].set_ylabel("샘플/초")
for ax in axes:
    ax.set_xlabel("batch_size (B)")

fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "e5_batch_size.png")
fig.savefig(out, dpi=120)
print(f"\n그래프 저장: {out}")
