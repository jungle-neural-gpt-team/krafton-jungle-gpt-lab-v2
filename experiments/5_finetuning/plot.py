# 미세 튜닝 실험 그래프와 요약표
#   python experiments/5_finetuning/plot.py   → experiments/5_finetuning/plots/*.png, results/summary.txt
import os, json, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "plots")
os.makedirs(OUT, exist_ok=True)

R = {}
for f in glob.glob(os.path.join(RES, "*_s[0-9].json")):
    r = json.load(open(f, encoding="utf-8"))
    if "hist" in r:
        R[f"{r['name']}_s{r['seed']}"] = r


def get(k):
    return R.get(k)


def best_val(r):
    return max(r["hist"]["val_acc"])


def final_val(r):
    return r["hist"]["val_acc"][-1]


def curve(ax, key, label, color=None, ls="-", what="val_acc"):
    r = get(key)
    if r:
        ax.plot(r["hist"]["epoch"], [v * 100 for v in r["hist"][what]], ls, color=color, label=label)


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=120); plt.close(fig)


lines = []
def say(s=""):
    print(s); lines.append(s)


# 1) 학습 범위 (검증 / 훈련 정확도를 각각 한 장씩)
for what, fname, ylab, title in [("val_acc", "scope_val_curves.png", "검증 정확도 (%)", "학습 범위별 검증 정확도 (lr 5e-5, 리뷰 1만 개)"),
                                 ("train_acc", "scope_train_curves.png", "훈련 정확도 (%, 훈련 배치 20개로 잼)", "학습 범위별 훈련 정확도 (lr 5e-5, 리뷰 1만 개)")]:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for scope, col, lab in [("full", "tab:red", "전체"), ("last", "tab:blue", "마지막 블록+norm+head"), ("head", "tab:gray", "head만")]:
        for s_, ls in [(1, "-"), (2, "--")]:
            curve(ax, f"{scope}_s{s_}", f"{lab} seed {s_}", col, ls, what)
    ax.axhline(50, color="k", lw=0.8, ls=":"); ax.set_xlabel("epoch"); ax.set_ylabel(ylab); ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="lower right"); ax.set_title(title)
    save(fig, fname)
say("[학습 범위] lr 5e-5, 리뷰 1만 개, 3 epoch")
for scope, lab in [("head", "head만"), ("last", "마지막 블록+norm+head"), ("full", "전체")]:
    rs = [get(f"{scope}_s{s}") for s in (1, 2) if get(f"{scope}_s{s}")]
    if rs:
        say(f"  {lab:20s} 학습 파라미터 {rs[0]['trainable']:>9,} | test " + " / ".join(f"{r['test_acc'] * 100:.1f}%" for r in rs)
            + f" | 학습 시간 {sum(r['train_time'] for r in rs) / len(rs) / 60:.0f}분")

# 2) 학습률 × 범위
LRS = ["1e-5", "5e-5", "2e-4", "5e-4", "1e-3", "2e-3", "5e-3"]
fig, ax = plt.subplots(figsize=(7, 4.5))
say("\n[학습률 × 범위] 검증 정확도 최고값 (괄호: test)")
for scope, col, lab in [("full", "tab:red", "전체"), ("last", "tab:blue", "마지막 블록+norm+head"), ("head", "tab:gray", "head만")]:
    xs, ys, txt = [], [], []
    for i, lr in enumerate(LRS):
        r = get(f"{scope}_s1") if lr == "5e-5" else get(f"hp_{scope}_lr{lr}_s1")
        if r:
            xs.append(i); ys.append(best_val(r) * 100); txt.append(f"{lr} {best_val(r) * 100:.1f}({r['test_acc'] * 100:.1f})")
    ax.plot(xs, ys, "o-", color=col, label=lab)
    say(f"  {lab:20s} " + " | ".join(txt))
ax.set_xticks(range(len(LRS))); ax.set_xticklabels(LRS); ax.set_xlabel("학습률"); ax.set_ylabel("검증 정확도 최고값 (%)")
ax.set_title("학습 범위마다 알맞은 학습률이 다르다"); ax.grid(alpha=0.3); ax.legend()
save(fig, "hp_lr_scope.png")

# 3) 사전 학습 vs 무작위, 데이터 양
#    무작위 시작 모델의 학습률은 리뷰 1만 개에서 검증 정확도가 가장 좋았던 값을 모든 리뷰 수에 쓴다
RAND_LRS = ["5e-5", "2e-4", "5e-4", "1e-3"]
def rand_key(lr, n):
    return f"random_lr{lr}_n{n}_s1"
cands = [(best_val(get(rand_key(lr, 10000))), lr) for lr in RAND_LRS if get(rand_key(lr, 10000))]
RAND_BEST = max(cands)[1] if cands else "5e-5"
fig, ax = plt.subplots(figsize=(7, 4.5))
say("\n[사전 학습 vs 무작위 시작] 전체 학습, 모두 1,875 step, test 정확도")
curves = [("pre", "5e-5", "tab:red", "o-", "파운데이션 모델에서 시작 (lr 5e-5)"),
         ("random", RAND_BEST, "dimgray", "o-", f"무작위 가중치에서 시작 (lr {RAND_BEST}, 검증으로 고름)")]
for init, lr, col, sty, lab in curves:
    xs, ys = [], []
    for n in (1000, 5000, 10000):
        r = get("full_s1" if n == 10000 else f"pre_n{n}_s1") if init == "pre" else get(rand_key(lr, n))
        if r:
            xs.append(n); ys.append(r["test_acc"] * 100)
            ax.annotate(f"{r['test_acc'] * 100:.1f}", (n, r["test_acc"] * 100), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=col)
    ax.plot(xs, ys, sty, color=col, label=lab)
    say(f"  {lab:34s} " + " | ".join(f"{x:,}개 {y:.1f}%" for x, y in zip(xs, ys)))
ax.axhline(50, color="k", lw=0.8, ls=":"); ax.set_xscale("log"); ax.set_xticks([1000, 5000, 10000]); ax.set_xticklabels(["1천", "5천", "1만"])
ax.set_xlabel("훈련 리뷰 수"); ax.set_ylabel("test 정확도 (%)"); ax.set_title("같은 step 수에서 사전 학습 유무와 데이터 양"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
save(fig, "pretrain_vs_random.png")

# 3-2) 무작위 시작 모델에 더 큰 학습률을 주면 따라잡는가 (리뷰 1만 개, 전체 학습)
rows = [(lr, get(rand_key(lr, 10000))) for lr in RAND_LRS if get(rand_key(lr, 10000))]
if rows and get("full_s1"):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, (lr, r) in enumerate(rows):
        ax.bar(i - 0.19, best_val(r) * 100, 0.38, color="tab:gray", label="검증 최고" if i == 0 else None)
        ax.bar(i + 0.19, r["test_acc"] * 100, 0.38, color="dimgray", label="test" if i == 0 else None)
        ax.text(i - 0.19, best_val(r) * 100 + 0.4, f"{best_val(r) * 100:.1f}", ha="center", fontsize=9)
        ax.text(i + 0.19, r["test_acc"] * 100 + 0.4, f"{r['test_acc'] * 100:.1f}", ha="center", fontsize=9)
    ax.axhline(get("full_s1")["test_acc"] * 100, color="tab:red", ls="--", label=f"파운데이션 모델에서 시작, lr 5e-5 (test {get('full_s1')['test_acc'] * 100:.1f}%)")
    ax.axhline(50, color="k", lw=0.8, ls=":")
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([f"lr {lr}" for lr, _ in rows]); ax.set_ylim(45, 92)
    ax.set_ylabel("정확도 (%)"); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=9, loc="upper left")
    ax.set_title("무작위 가중치에서 시작한 모델의 학습률 고르기 (리뷰 1만 개, 전체 학습)")
    save(fig, "random_lr_check.png")
    say("\n[무작위 시작 + 학습률] 리뷰 1만 개, 전체 학습 (검증 최고 / test)")
    for lr, r in rows:
        say(f"  lr {lr:5s} {best_val(r) * 100:5.1f}% / {r['test_acc'] * 100:5.1f}%")

# 4) 파운데이션 모델 비교, 분류 위치 비교, pad 길이 테스트 (각각 한 장)
fig, ax = plt.subplots(figsize=(8, 4.8))
curve(ax, "last_s1", "개선한 파운데이션 모델 (사전 학습 val loss 5.284)", "tab:blue")
curve(ax, "basicfound_s1", "Basic 기준 파운데이션 모델", "tab:orange")
ax.axhline(50, color="k", lw=0.8, ls=":"); ax.set_xlabel("epoch"); ax.set_ylabel("검증 정확도 (%)"); ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="lower right"); ax.set_title("어떤 파운데이션 모델에서 시작하는가 (마지막 블록+norm+head 학습)")
save(fig, "foundation_compare.png")

fig, ax = plt.subplots(figsize=(8, 4.8))
curve(ax, "last_s1", "마지막 실제 token (우리 last_token_logits)", "tab:blue")
curve(ax, "book_s1", "교재 [:, -1, :] (모든 리뷰를 128까지 pad)", "tab:purple")
ax.axhline(50, color="k", lw=0.8, ls=":"); ax.set_xlabel("epoch"); ax.set_ylabel("검증 정확도 (%)"); ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="lower right"); ax.set_title("어느 위치의 출력으로 분류하는가 (학습 중 검증 정확도)")
save(fig, "pooling_curves.png")

pt = os.path.join(RES, "padtest.json")
if os.path.exists(pt):
    p = json.load(open(pt, encoding="utf-8"))
    conds = list(p["last_s1"].keys())
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, (k, col, lab) in enumerate([("last_s1", "tab:blue", "마지막 실제 token"), ("booksave_s1", "tab:purple", "교재 [:, -1, :]")]):
        xs = [j + (i - 0.5) * 0.38 for j in range(len(conds))]
        vals = [p[k][c] * 100 for c in conds]
        ax.bar(xs, vals, 0.38, color=col, label=lab)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds); ax.set_ylim(60, 80)
    ax.set_ylabel("test 정확도 (%)"); ax.grid(alpha=0.3, axis="y"); ax.legend(loc="upper left")
    ax.set_title(f"평가할 때 pad 길이만 바꿨을 때 (64 token 이하 test 리뷰 {p['n_reviews']:,}개)")
    save(fig, "pooling_padtest.png")
say("\n[파운데이션 모델] 마지막 블록+norm+head, test: "
    + ", ".join(f"{lab} {get(k)['test_acc'] * 100:.1f}%" for k, lab in [("last_s1", "개선 모델"), ("basicfound_s1", "Basic 기준")] if get(k)))
say("[분류 위치] test: " + ", ".join(f"{lab} {get(k)['test_acc'] * 100:.1f}%" for k, lab in [("last_s1", "마지막 유효 token"), ("book_s1", "교재 [:, -1, :]")] if get(k)))
pt = os.path.join(RES, "padtest.json")
if os.path.exists(pt):
    p = json.load(open(pt, encoding="utf-8"))
    say(f"  pad 길이만 바꿔 평가 (64 token 이하 test 리뷰 {p['n_reviews']:,}개):")
    for k, lab in [("last_s1", "마지막 유효 token"), ("booksave_s1", "교재 [:, -1, :]")]:
        say(f"    {lab:14s} " + " | ".join(f"{a} {v * 100:.1f}%" for a, v in p[k].items()))

# 5) 2단계
say("\n[탐색 2단계] 기준: 전체 학습, lr 5e-5, dropout 0.1, batch 16, weight decay 0.1 (검증 최고 / 마지막 / test)")
base = get("full_s1")
rows = [("기준 seed 1", base), ("기준 seed 2", get("full_s2"))] + [
    (lab, get(k)) for k, lab in [("hp2_full_last2_s1", "마지막 블록 2개+norm+head"), ("hp2_full_drop0.0_s1", "dropout 0.0"),
                                 ("hp2_full_drop0.2_s1", "dropout 0.2"), ("hp2_full_drop0.4_s1", "dropout 0.4"),
                                 ("hp2_full_batch8_s1", "batch 8 seed 1"), ("hp2_full_batch8_s2", "batch 8 seed 2"), ("hp2_full_batch32_s1", "batch 32"),
                                 ("hp2_full_wd0.0_s1", "weight decay 0"), ("hp2_full_wd0.01_s1", "weight decay 0.01")]]
rows = [(l, r) for l, r in rows if r]
for lab, r in rows:
    say(f"  {lab:24s} {best_val(r) * 100:5.1f}% / {final_val(r) * 100:5.1f}% / {r['test_acc'] * 100:5.1f}%")
if rows:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    labs = [l for l, _ in rows][::-1]; vals = [best_val(r) * 100 for _, r in rows][::-1]
    cols = ["tab:gray" if l.startswith("기준") else ("tab:red" if l.startswith("batch 8") else "tab:blue") for l in labs]
    b1, b2 = best_val(get("full_s1")) * 100, best_val(get("full_s2")) * 100
    ax.axvspan(min(b1, b2), max(b1, b2), color="gray", alpha=0.2, label=f"기준 seed 2개 사이 ({min(b1, b2):.1f}~{max(b1, b2):.1f}%)")
    ax.barh(labs, vals, color=cols)
    ax.set_xlim(min(vals) - 1.5, max(vals) + 1)
    for i, v in enumerate(vals):
        ax.text(v + 0.08, i, f"{v:.1f}", va="center", fontsize=9)
    ax.set_xlabel("검증 정확도 최고값 (%)"); ax.set_title("전체 학습 기준에서 한 가지씩 바꿨을 때"); ax.grid(alpha=0.3, axis="x")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, "hp_stage2.png")

# 6) gradient / 가중치 변화
gp = os.path.join(RES, "grad_summary.json")
if os.path.exists(gp):
    g = json.load(open(gp, encoding="utf-8"))
    groups = ["tok_emb", "pos_emb", "block0", "block1", "block2", "block3", "final_norm", "out_head"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    w = 0.27
    for i, (s_, col, lab) in enumerate([("head", "tab:gray", "head만"), ("last", "tab:blue", "마지막 블록+norm+head"), ("full", "tab:red", "전체")]):
        vals = [g["grad_start"][s_].get(k) for k in groups]
        ax.bar([j + (i - 1) * w for j in range(len(groups))], [v or 0 for v in vals], w, color=col, label=lab)
    ax.set_yscale("symlog", linthresh=1); ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, rotation=30)
    ax.set_ylabel("gradient 크기 (배치 20개 합, 로그 눈금)"); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=9, loc="upper left")
    ax.set_title("학습 시작 시점의 층별 gradient (막대가 없으면 얼려서 계산하지 않은 층)")
    save(fig, "grad_start.png")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (s_, col, lab) in enumerate([("last", "tab:blue", "마지막 블록+norm+head"), ("full", "tab:red", "전체")]):
        wc = g["weight_change"][s_] or {}
        ax.bar([j + (i - 0.5) * 0.4 for j in range(len(groups) - 1)], [wc.get(k, 0) * 100 for k in groups[:-1]], 0.4, color=col, label=lab)
    ax.set_xticks(range(len(groups) - 1)); ax.set_xticklabels(groups[:-1], rotation=30)
    ax.set_ylabel("바뀐 크기 ÷ 원래 크기 (%)"); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=9, loc="upper left")
    ax.set_title("학습이 끝난 뒤 사전 학습 가중치가 바뀐 정도 (out_head는 새로 만든 층이라 제외)")
    save(fig, "weight_change.png")
    say("\n[gradient] 학습 시작 시점 층별 gradient 크기 (None = 얼려서 계산 안 함)")
    for s in ("head", "last", "full"):
        say(f"  {s:5s} " + " | ".join(f"{k} {'-' if g['grad_start'][s].get(k) is None else format(g['grad_start'][s][k], '.2f')}" for k in groups))
    say("[가중치 변화] 바뀐 크기 ÷ 원래 크기")
    for s in ("last", "full"):
        if g["weight_change"][s]:
            say(f"  {s:5s} " + " | ".join(f"{k} {v * 100:.1f}%" for k, v in g["weight_change"][s].items()))

open(os.path.join(RES, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
