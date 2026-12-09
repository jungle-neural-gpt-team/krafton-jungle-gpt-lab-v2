# max_length 실험: 리뷰 길이 분포와, max_length별로 리뷰가 통째로 들어가는 비율·학습 샘플 수
# 설계: PR #4 experiments_design.md의 E2 (후보 32 / 64 / 128 / 256, E1에서 고른 vocab 1000 고정)
# 학습 시간·loss·검증 정확도는 모델이 완성되는 Day 7에 이어서 측정한다.
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
from src.bpe import BPETokenizer
from src.dataset import GPTDatasetV1

CANDIDATES = [32, 64, 128, 256]
EMB_DIM = 128          # Light 설정 emb_dim
BATCH = 8              # Light 설정 batch_size

tok = BPETokenizer().load(os.path.join(ROOT, "data", "nsmc_bpe_vocab_light.json"))   # E1 결과: vocab 1000
raw = open(os.path.join(ROOT, "data", "nsmc_lm_train.txt"), encoding="utf-8").read()[:100_000]
val = [l for l in open(os.path.join(ROOT, "data", "nsmc_lm_val.txt"), encoding="utf-8").read().splitlines() if l.strip()][:2000]

# 1) 검증 리뷰 2,000개의 token 길이 분포
lengths = sorted(len(tok.encode(r)) for r in val)
def pct(p):
    return lengths[int(len(lengths) * p) - 1]
print(f"검증 리뷰 {len(lengths)}개 token 길이 | 평균 {sum(lengths) / len(lengths):.1f} | "
      f"중앙값 {pct(0.5)} | 90% {pct(0.9)} | 95% {pct(0.95)} | 99% {pct(0.99)} | 최대 {lengths[-1]}")

# 2) 학습 텍스트(Light 10만 자)를 한 번만 encode
train_ids = tok.encode(raw)
class Cached:
    def encode(self, _):
        return train_ids
print(f"학습 텍스트 100,000자 → token {len(train_ids):,}개\n")

rows = []
for L in CANDIDATES:
    fit = sum(1 for n in lengths if n <= L)                       # 리뷰가 통째로 들어가는 개수
    cut = sum(max(0, n - L) for n in lengths)                     # 잘려 나가는 token 총개수
    ds = GPTDatasetV1(raw, Cached(), max_length=L, stride=L)      # stride = max_length (겹침 없음)
    samples = len(ds)
    used = samples * L / len(train_ids)                            # 학습 텍스트 중 샘플에 쓰인 비율
    pos_params = L * EMB_DIM                                       # pos_emb 표 크기 (L, C)
    batch_mb = BATCH * L * EMB_DIM * 4 / 1024**2                   # 입력 임베딩 (B, L, C) float32 크기
    rows.append((L, fit, cut, samples, used, pos_params, batch_mb))
    print(f"max_length {L:>3} | 리뷰 수용 {fit:>4}/{len(lengths)} ({fit / len(lengths) * 100:5.1f}%) | "
          f"잘리는 token {cut:>6,}개 ({cut / sum(lengths) * 100:4.1f}%) | 학습 샘플 {samples:>5,}개 | "
          f"텍스트 사용 {used * 100:5.1f}% | pos_emb 파라미터 {pos_params:>6,} | 입력 임베딩 1 batch {batch_mb:.2f}MB")

# ---------------- 그래프 ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
colors = ["tab:orange", "tab:blue", "tab:green", "tab:purple"]

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
axes[0].hist(lengths, bins=range(0, max(lengths) + 5, 4), color="gray", alpha=0.7)
for L, c in zip(CANDIDATES, colors):
    axes[0].axvline(L, color=c, linestyle="--", label=f"max_length {L}")
axes[0].set_title("검증 리뷰 token 길이 분포 (vocab 1000)")
axes[0].set_xlabel("리뷰 하나의 token 수")
axes[0].set_ylabel("리뷰 개수")
axes[0].legend()

labels = [str(r[0]) for r in rows]
fits = [r[1] / len(lengths) * 100 for r in rows]
bars = axes[1].bar(labels, fits, color=colors)
for b, v in zip(bars, fits):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center")
axes[1].set_ylim(0, 110)
axes[1].set_title("리뷰가 통째로 들어가는 비율")
axes[1].set_xlabel("max_length")
axes[1].set_ylabel("%")

samples = [r[3] for r in rows]
bars = axes[2].bar(labels, samples, color=colors)
for b, v in zip(bars, samples):
    axes[2].text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:,}", ha="center")
axes[2].set_title("학습 샘플 수 (Light 10만 자, stride = max_length)")
axes[2].set_xlabel("max_length")
axes[2].set_ylabel("샘플 수")

fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", "max_length.png")
fig.savefig(out, dpi=120)
print(f"\n그래프 저장: {out}")
