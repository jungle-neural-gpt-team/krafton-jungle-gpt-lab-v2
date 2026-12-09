# 단어장 크기 실험: Smoke(vocab 300, context 32) vs Light(vocab 1000, context 64) 토크나이저 비교
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from src.bpe import BPETokenizer, get_pair_counts, merge_pair

print("준비 완료")

# ---------------------------------------------------------------
# 2단계: 우리 train으로 Smoke·Light 어휘사전을 직접 학습하고, 과제가 준 파일과 비교
# ---------------------------------------------------------------
import json, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
raw = open(os.path.join(ROOT, "data", "nsmc_lm_train.txt"), encoding="utf-8").read()

SETTINGS = {                     # src/configs.py SMOKE_DATA, LIGHT_DATA와 같은 값
    "smoke": {"chars": 5_000,   "vocab_size": 300,  "context": 32},
    "light": {"chars": 100_000, "vocab_size": 1000, "context": 64},
}

TRAIN_AGAIN = False  # True로 바꾸면 2단계 학습을 다시 실행 (Light는 약 25초)

tokenizers = {}
for name, s in SETTINGS.items():
    if not TRAIN_AGAIN:
        # 2단계에서 우리 train 결과 = 제공 파일임을 확인했으니, 이후에는 파일을 불러와 시간을 아낌
        tokenizers[name] = BPETokenizer().load(os.path.join(ROOT, "data", f"nsmc_bpe_vocab_{name}.json"))
        continue
    start = time.time()
    tok = BPETokenizer(vocab_size=s["vocab_size"]).train(raw[: s["chars"]])
    seconds = time.time() - start

    ref = json.load(open(os.path.join(ROOT, "data", f"nsmc_bpe_vocab_{name}.json"), encoding="utf-8"))
    same = [list(p) for p in tok.merges] == ref["merges"]

    tokenizers[name] = tok
    print(f"[{name}] 학습 글자 수 {s['chars']:,} | 어휘사전 {len(tok)}줄 | merge {len(tok.merges)}번 "
          f"| 학습 시간 {seconds:.1f}초 | 제공 파일과 같음: {same}")

# ---------------------------------------------------------------
# 3단계: val 리뷰를 두 어휘사전으로 encode해서 리뷰 하나당 token 수 비교
# ---------------------------------------------------------------
val_lines = open(os.path.join(ROOT, "data", "nsmc_lm_val.txt"), encoding="utf-8").read().splitlines()
reviews = [line for line in val_lines if line.strip()][:2000]   # 빈 줄 빼고 앞 리뷰 2,000개

token_counts = {}
for name, tok in tokenizers.items():
    token_counts[name] = [len(tok.encode(r)) for r in reviews]   # 리뷰마다 token 개수

chars = [len(r) for r in reviews]
print(f"\n리뷰 {len(reviews)}개 | 리뷰당 평균 글자 수 {sum(chars) / len(chars):.1f}")
for name, counts in token_counts.items():
    avg = sum(counts) / len(counts)
    print(f"[{name}] 리뷰당 평균 token 수 {avg:.1f} | token 하나당 평균 글자 수 {sum(chars) / sum(counts):.2f}")

example = reviews[0]
print(f"\n예시 리뷰: {example}")
for name, tok in tokenizers.items():
    ids = tok.encode(example)
    print(f"[{name}] {len(ids)}개 → {[tok.decode([i]) for i in ids]}")

# ---------------------------------------------------------------
# 4단계: 리뷰 하나가 context(모델이 한 번에 보는 token 수) 안에 통째로 들어가는 비율
# ---------------------------------------------------------------
print()
for name, counts in token_counts.items():
    ctx = SETTINGS[name]["context"]
    fit = sum(1 for c in counts if c <= ctx)
    print(f"[{name}] context {ctx} | 리뷰가 통째로 들어가는 비율 {fit / len(counts) * 100:.1f}% "
          f"({fit}/{len(counts)}개) | 가장 긴 리뷰 {max(counts)} token")

# ---------------------------------------------------------------
# 5단계: 그래프로 그려서 PNG 파일로 저장
# ---------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")                                   # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"            # 한글 글꼴 (Windows 기본)
plt.rcParams["axes.unicode_minus"] = False

colors = {"smoke": "tab:orange", "light": "tab:blue"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# 왼쪽: 리뷰당 token 수 분포 + context 선
bins = range(0, 160, 4)
for name, counts in token_counts.items():
    ax1.hist(counts, bins=bins, alpha=0.5, color=colors[name],
             label=f"{name} (vocab {SETTINGS[name]['vocab_size']}), 평균 {sum(counts) / len(counts):.1f}")
    ax1.axvline(SETTINGS[name]["context"], color=colors[name], linestyle="--",
                label=f"{name} context {SETTINGS[name]['context']}")
ax1.set_title("리뷰 하나당 token 수 분포 (val 리뷰 2,000개)")
ax1.set_xlabel("리뷰 하나의 token 수")
ax1.set_ylabel("리뷰 개수")
ax1.legend()

# 오른쪽: context 안에 통째로 들어가는 리뷰 비율
names = list(token_counts)
ratios = [sum(1 for c in token_counts[n] if c <= SETTINGS[n]["context"]) / len(token_counts[n]) * 100 for n in names]
bars = ax2.bar([f"{n}\n(vocab {SETTINGS[n]['vocab_size']}, context {SETTINGS[n]['context']})" for n in names],
               ratios, color=[colors[n] for n in names])
for bar, r in zip(bars, ratios):
    ax2.text(bar.get_x() + bar.get_width() / 2, r + 1, f"{r:.1f}%", ha="center")
ax2.set_ylim(0, 105)
ax2.set_title("리뷰가 context 안에 통째로 들어가는 비율")
ax2.set_ylabel("%")

fig.tight_layout()
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots", "vocab_size.png")
fig.savefig(out_path, dpi=120)
print(f"\n그래프 저장: {out_path}")
