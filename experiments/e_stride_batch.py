# stride·batch 크기 데이터 쪽 비교: 샘플 수, token 반복 횟수, 1 epoch당 step 수
# (학습 결과(loss)에 주는 영향은 Day 7에 모델로 확인)
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.bpe import BPETokenizer
from src.dataset import GPTDatasetV1

raw = open(os.path.join(ROOT, "data", "nsmc_lm_train.txt"), encoding="utf-8").read()

SETTINGS = {                     # src/configs.py와 같은 값
    "smoke": {"chars": 5_000,   "context": 32, "batch_size": 4},
    "light": {"chars": 100_000, "context": 64, "batch_size": 8},
}
STRIDE_FRACTIONS = [1/8, 1/4, 1/2, 1]   # stride = context × 이 값
BATCH_SIZES = [2, 4, 8, 16, 32]

results = {}
for name, s in SETTINGS.items():
    tok = BPETokenizer().load(os.path.join(ROOT, "data", f"nsmc_bpe_vocab_{name}.json"))
    text = raw[: s["chars"]]
    ids = tok.encode(text)                     # encode는 한 번만 (Light는 몇 초 걸림)
    n_tokens = len(ids)
    ctx = s["context"]

    class Cached:                              # GPTDatasetV1이 encode를 부르면 미리 만든 결과를 돌려줌
        def encode(self, _):
            return ids
    tok = Cached()
    print(f"\n[{name}] 텍스트 {s['chars']:,}자 → token {n_tokens:,}개, context {ctx}")

    rows = []
    for f in STRIDE_FRACTIONS:
        stride = int(ctx * f)
        ds = GPTDatasetV1(text, tok, max_length=ctx, stride=stride)
        samples = len(ds)
        repeat = samples * ctx / n_tokens          # 입력 token 총개수 ÷ 원래 token 수 = token 하나가 평균 몇 번 쓰이나
        rows.append((stride, samples, repeat))
        print(f"  stride {stride:>3} | 샘플 {samples:>6,}개 | token 하나당 평균 {repeat:.2f}번 등장")

    ds_ctx = GPTDatasetV1(text, tok, max_length=ctx, stride=ctx)   # 노트북 설정 stride = context
    steps = [(b, len(ds_ctx) // b) for b in BATCH_SIZES]           # drop_last=True면 1 epoch당 step 수
    for b, st in steps:
        print(f"  batch {b:>2} (stride {ctx}) | 1 epoch당 step {st:>5,}번 | 한 batch token 수 B×T = {b * ctx:,}")
    results[name] = {"rows": rows, "steps": steps, "ctx": ctx, "batch": s["batch_size"]}

# ---------------- 그래프 ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
colors = {"smoke": "tab:orange", "light": "tab:blue"}
labels = ["ctx/8", "ctx/4", "ctx/2", "ctx"]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for name, r in results.items():
    samples = [row[1] for row in r["rows"]]
    repeats = [row[2] for row in r["rows"]]
    axes[0].plot(labels, samples, "o-", color=colors[name], label=f"{name} (context {r['ctx']})")
    for x, y in zip(labels, samples):
        axes[0].annotate(f"{y:,}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    axes[1].plot(labels, repeats, "o-", color=colors[name], label=f"{name} (context {r['ctx']})")
    for x, y in zip(labels, repeats):
        axes[1].annotate(f"{y:.1f}번", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    bs = [b for b, _ in r["steps"]]
    st = [s for _, s in r["steps"]]
    axes[2].plot(bs, st, "o-", color=colors[name], label=f"{name} (과제 batch {r['batch']})")
    axes[2].scatter([r["batch"]], [dict(r["steps"])[r["batch"]]], s=120, facecolors="none", edgecolors=colors[name])

axes[0].set_title("stride별 샘플(줄) 수")
axes[0].set_xlabel("stride")
axes[0].set_ylabel("샘플 수")
axes[0].set_yscale("log")
axes[1].set_title("stride별 token 하나가 입력에 등장하는 평균 횟수")
axes[1].set_xlabel("stride")
axes[1].set_ylabel("평균 등장 횟수")
axes[2].set_title("batch 크기별 1 epoch당 업데이트(step) 수 (stride = context)")
axes[2].set_xlabel("batch 크기")
axes[2].set_ylabel("step 수")
axes[2].set_xscale("log", base=2)
axes[2].set_xticks(BATCH_SIZES, [str(b) for b in BATCH_SIZES])
axes[2].set_yscale("log")
for ax in axes:
    ax.legend()
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "e_stride_batch.png")
fig.savefig(out, dpi=120)
print(f"\n그래프 저장: {out}")
