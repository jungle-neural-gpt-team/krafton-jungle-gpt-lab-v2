# 임베딩 크기(emb_dim) 실험: emb_dim을 바꾸면 임베딩·출력층 파라미터와 메모리가 어떻게 바뀌는가 (학습 전 측정)
# 설계: PR #4 experiments_design.md의 E4 (후보 64 / 128 / 192, n_heads 고정)
# 고정: vocab 1000 (E1), max_length 128 (E5), stride 128 (E6), batch 8 (Light)
# TransformerBlock을 포함한 전체 파라미터·학습 시간·loss는 모델이 완성되는 Day 6~7에 측정한다.
import sys, os, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
import torch
from torch import nn
from src.bpe import BPETokenizer
from src.dataset import create_dataloader_v1

VOCAB, MAX_LENGTH, STRIDE, BATCH = 1000, 128, 128, 8
EMB_DIMS = [64, 128, 192]

tok = BPETokenizer().load(os.path.join(ROOT, "data", "nsmc_bpe_vocab_light.json"))
raw = open(os.path.join(ROOT, "data", "nsmc_lm_train.txt"), encoding="utf-8").read()[:100_000]
loader = create_dataloader_v1(raw, tok, batch_size=BATCH, max_length=MAX_LENGTH, stride=STRIDE,
                              shuffle=False, drop_last=True)
batches = [x for x, _ in loader]
print(f"학습 batch {len(batches)}개, 입력 shape {tuple(batches[0].shape)} = (B, T)\n")

rows = []
for C in EMB_DIMS:
    torch.manual_seed(123)
    tok_emb = nn.Embedding(VOCAB, C)                  # model.py 94줄과 같은 층
    pos_emb = nn.Embedding(MAX_LENGTH, C)             # model.py 95줄
    out_head = nn.Linear(C, VOCAB, bias=False)        # model.py 100줄
    n_tok = sum(p.numel() for p in tok_emb.parameters())
    n_pos = sum(p.numel() for p in pos_emb.parameters())
    n_out = sum(p.numel() for p in out_head.parameters())
    x_mb = BATCH * MAX_LENGTH * C * 4 / 1024**2       # 입력 임베딩 (B, T, C) float32
    logit_mb = BATCH * MAX_LENGTH * VOCAB * 4 / 1024**2   # 출력 logits (B, T, vocab) — C와 무관

    with torch.no_grad():                              # 1 epoch 동안 임베딩 → 출력층만 통과시키는 시간
        start = time.time()
        for _ in range(5):
            for idx in batches:
                x = tok_emb(idx) + pos_emb(torch.arange(MAX_LENGTH))   # (B, T, C)
                logits = out_head(x)                                    # (B, T, vocab)
        sec = (time.time() - start) / 5
    rows.append((C, n_tok, n_pos, n_out, x_mb, sec))
    print(f"emb_dim {C:>3} | tok_emb {n_tok:>7,} | pos_emb {n_pos:>6,} | out_head {n_out:>7,} | "
          f"합계 {n_tok + n_pos + n_out:>7,} | 입력 임베딩 1 batch {x_mb:.2f}MB (logits {logit_mb:.2f}MB) | "
          f"임베딩+출력층 1 epoch {sec * 1000:.0f}ms")

# ---------------- 그래프 ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
labels = [str(r[0]) for r in rows]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
tok_v = [r[1] for r in rows]; pos_v = [r[2] for r in rows]; out_v = [r[3] for r in rows]
axes[0].bar(labels, tok_v, label="tok_emb (vocab × C)", color="tab:blue")
axes[0].bar(labels, pos_v, bottom=tok_v, label="pos_emb (T × C)", color="tab:green")
axes[0].bar(labels, out_v, bottom=[a + b for a, b in zip(tok_v, pos_v)], label="out_head (C × vocab)", color="tab:orange")
for i, r in enumerate(rows):
    axes[0].text(i, r[1] + r[2] + r[3], f"{r[1] + r[2] + r[3]:,}", ha="center", va="bottom")
axes[0].set_title("임베딩·출력층 파라미터 수")
axes[0].legend()

vals = [r[4] for r in rows]
bars = axes[1].bar(labels, vals, color="tab:purple")
for b, v in zip(bars, vals):
    axes[1].text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:.2f}MB", ha="center")
axes[1].set_title(f"입력 임베딩 1 batch 메모리 (B={BATCH}, T={MAX_LENGTH})")
axes[1].set_ylabel("MB")

vals = [r[5] * 1000 for r in rows]
bars = axes[2].bar(labels, vals, color="tab:gray")
for b, v in zip(bars, vals):
    axes[2].text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:.0f}ms", ha="center")
axes[2].set_title("임베딩 + 출력층 1 epoch 통과 시간 (CPU)")
axes[2].set_ylabel("ms")
for ax in axes:
    ax.set_xlabel("emb_dim (C)")

fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", "embedding_dim.png")
fig.savefig(out, dpi=120)
print(f"\n그래프 저장: {out}")
