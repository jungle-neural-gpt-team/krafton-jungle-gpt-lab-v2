# stride 실험: 샘플을 겹치게 자르면 샘플 수, 중복, 타깃이 보는 문맥 길이가 어떻게 바뀌는가
# 설계: PR #4 experiments_design.md의 E3 (후보 = max_length의 1/4, 1/2, 3/4, 1배)
# 고정: vocab 1000 (E1), max_length 128 (E5에서 선택: 감성 분류에서 리뷰 99.8%를 통째로 담기 위해)
# loss·검증 정확도는 Day 7에 이어서 측정한다.
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
from src.bpe import BPETokenizer
from src.dataset import GPTDatasetV1

MAX_LENGTH = 128
STRIDES = [MAX_LENGTH // 4, MAX_LENGTH // 2, MAX_LENGTH * 3 // 4, MAX_LENGTH]   # 32 / 64 / 96 / 128

tok = BPETokenizer().load(os.path.join(ROOT, "data", "nsmc_bpe_vocab_light.json"))
raw = open(os.path.join(ROOT, "data", "nsmc_lm_train.txt"), encoding="utf-8").read()[:100_000]
train_ids = tok.encode(raw)
class Cached:
    def encode(self, _):
        return train_ids
print(f"학습 텍스트 100,000자 → token {len(train_ids):,}개, max_length {MAX_LENGTH}\n")

rows = []
for stride in STRIDES:
    ds = GPTDatasetV1(raw, Cached(), max_length=MAX_LENGTH, stride=stride)
    samples = len(ds)
    total = samples * MAX_LENGTH                        # 모든 샘플의 입력 token 총개수
    covered = set()
    for i in range(0, len(train_ids) - MAX_LENGTH, stride):
        covered.update(range(i, i + MAX_LENGTH))       # 입력에 한 번이라도 들어간 위치
    unique = len(covered)
    overlap = max(0, MAX_LENGTH - stride)               # 이웃한 두 샘플이 겹치는 token 수
    dup = 1 - unique / total                            # 전체 입력 중 중복된 비율
    repeat = total / unique                              # 한 위치가 평균 몇 번 쓰이나
    rows.append((stride, samples, overlap, dup, repeat))
    print(f"stride {stride:>3} ({stride / MAX_LENGTH:.2f}배) | 샘플 {samples:>5,}개 | 이웃 샘플 겹침 {overlap:>3} token | "
          f"전체 중복률 {dup * 100:5.1f}% | token 평균 {repeat:.2f}번 사용")

# ---------------- 그래프 ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
labels = [f"{r[0]}\n({r[0] / MAX_LENGTH:.2f}배)" for r in rows]
colors = ["tab:red", "tab:orange", "tab:green", "tab:blue"]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
vals = [r[1] for r in rows]
bars = axes[0].bar(labels, vals, color=colors)
for b, v in zip(bars, vals):
    axes[0].text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:,}", ha="center")
axes[0].set_title("stride별 학습 샘플 수")
axes[0].set_ylabel("샘플 수")

vals = [r[2] for r in rows]
bars = axes[1].bar(labels, vals, color=colors)
for b, v in zip(bars, vals):
    axes[1].text(b.get_x() + b.get_width() / 2, v + 2, f"{v}", ha="center")
axes[1].set_title(f"이웃한 두 샘플이 겹치는 token 수 (max_length {MAX_LENGTH})")
axes[1].set_ylabel("token 수")
axes[1].set_ylim(0, MAX_LENGTH)

vals = [r[3] * 100 for r in rows]
bars = axes[2].bar(labels, vals, color=colors)
for b, v, r in zip(bars, vals, rows):
    axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%\n(평균 {r[4]:.2f}번)", ha="center")
axes[2].set_title("전체 입력 중 중복된 비율")
axes[2].set_ylabel("%")
axes[2].set_ylim(0, 100)
for ax in axes:
    ax.set_xlabel("stride")

fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", "stride.png")
fig.savefig(out, dpi=120)
print(f"\n그래프 저장: {out}")
