# Day 7 Basic 실험 그래프 (Colab T4 결과) + Light와 비교
#   결과 폴더: experiments/day7_basic_results (Colab 드라이브 day7_basic을 내려받아 푼 것)
#   그림: experiments/day7_basic_plots/basic_*.png, 숫자 요약: basic_summary.txt
import sys, os, json, math
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["DAY7_RES"] = os.path.join(HERE, "day7_basic_results")
sys.path.insert(0, HERE)
import torch
from day7_common import ROOT, RES, BASE, BASIC_BASE, load, build_model
from src.bpe import BPETokenizer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")

LIGHT_RES = os.path.join(HERE, "day7_results")
OUT = os.path.join(HERE, "day7_basic_plots")
os.makedirs(OUT, exist_ok=True)
VOCAB_BASIC = os.environ.get("BASIC_VOCAB", os.path.join(RES, "nsmc_bpe_vocab_basic.json"))
T, B = 128, 16
lines = []


def log(s=""):
    print(s); lines.append(s)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=120)
    plt.close(fig)
    log(f"  -> {name}")


def L(name):                                  # Light 결과
    return json.load(open(os.path.join(LIGHT_RES, f"{name}.json"), encoding="utf-8"))


def last(r, key="val"):
    return r[key][-1]


def curve(ax, r, x="tokens", key="val", label=None, **kw):
    xs = [v / 1000 for v in r[x]] if x == "tokens" else r[x]
    ax.plot(xs, r[key], label=label, **kw)


def xlabel(ax, x):
    ax.set_xlabel({"tokens": "학습한 token 수 (천 개)", "epoch": "epoch", "step": "step"}[x])


def compare(title, fname, runs, x="tokens", both=False, note=None):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for lab, r, col in runs:
        curve(ax, r, x, "val", f"{lab} (val)", color=col)
        if both:
            curve(ax, r, x, "train", f"{lab} (train)", color=col, ls="--", alpha=0.7)
    xlabel(ax, x); ax.set_ylabel("loss"); ax.set_title(title); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    if note:
        ax.text(0.99, 0.98, note, transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(fc="white", ec="0.7"))
    save(fig, fname)


def gpu_sec(r):
    return r["time"][-1]


base = load("basic_base")
lbase = L("e5_T64")
tok_b = BPETokenizer().load(VOCAB_BASIC)
tok_l = BPETokenizer().load(os.path.join(ROOT, "data", "nsmc_bpe_vocab_light.json"))
tokens_b = torch.load(os.path.join(RES, "tokens_basic.pt"))
tokens_l = torch.load(os.path.join(LIGHT_RES, "tokens_light.pt"))

# ---------------- seed ----------------
log("[seed] Basic 기준 설정을 seed만 바꿔 3번")
seeds = [("seed 123", base, "tab:blue"), ("seed 456", load("basic_seed_456"), "tab:orange"),
         ("seed 789", load("basic_seed_789"), "tab:green")]
vals = [last(r) for _, r, _ in seeds]
noise = max(vals) - min(vals)
for lab, r, _ in seeds:
    log(f"  {lab}: val {last(r):.3f}")
log(f"  흔들림(최대-최소) = {noise:.3f}")
compare("[Basic] seed만 바꿨을 때 val loss가 얼마나 흔들리나", "basic_seed.png", seeds,
        note=f"마지막 val loss 차이 최대 {noise:.3f}")

# ---------------- E1 Light vs Basic (단어장 + 규모) ----------------
log("[E1] Light(vocab 1000, ctx 64, 10만 자, 66만 파라미터) vs Basic(vocab 3000, ctx 128, 138만 자, 295만 파라미터)")
val_lines = open(os.path.join(ROOT, "data", "nsmc_lm_val.txt"), encoding="utf-8").read().splitlines()
reviews = [ln for ln in val_lines if ln.strip()][:2000]
stats = {}
for name, tok, ctx in [("Light", tok_l, 64), ("Basic", tok_b, 128)]:
    cnt = [len(tok.encode(r)) for r in reviews]
    stats[name] = dict(avg=sum(cnt) / len(cnt), fit=sum(c <= ctx for c in cnt) / len(cnt), ctx=ctx, cnt=cnt)
    log(f"  {name}: 리뷰당 평균 token {stats[name]['avg']:.1f} | context {ctx} 안에 들어가는 리뷰 {stats[name]['fit'] * 100:.1f}%")
ex = reviews[0]
for name, tok in [("Light", tok_l), ("Basic", tok_b)]:
    ids = tok.encode(ex)
    log(f"  예시 '{ex}' → {name} {len(ids)}개: {[tok.decode([i]) for i in ids]}")
k = {}
for name, d in [("Light", tokens_l), ("Basic", tokens_b)]:
    k[name] = (len(d["val"]) / d["val_chars"], len(d["train"]) / d["train_chars"])
    log(f"  {name}: 글자 1개당 token {k[name][0]:.3f} (val)")
for name, r in [("Light", lbase), ("Basic", base)]:
    kv = k[name][0]
    log(f"  {name}: 파라미터 {r['params']:,} | val loss(token당) {last(r):.3f} | 글자당 {last(r) * kv:.3f} | "
        f"step {r['step'][-1]} | 학습 token {r['tokens'][-1]:,}")
    log(f"     생성: {r['sample']!r}")
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for name, r, col in [("Light (5 epoch)", lbase, "tab:green"), ("Basic (2 epoch)", base, "tab:blue")]:
    kv = k[name.split()[0]][0]
    axs[0].plot([t / 1000 for t in r["tokens"]], [v * kv for v in r["val"]], color=col, label=name)
axs[0].set_xscale("log"); axs[0].xaxis.set_major_formatter(PLAIN)
axs[0].set_xlabel("학습한 token 수 (천 개, 로그 눈금)"); axs[0].set_ylabel("글자 1개당 val loss")
axs[0].set_title("글자 1개당 val loss (단어장이 달라도 비교 가능)"); axs[0].grid(alpha=0.3); axs[0].legend()
mx = max(max(s["cnt"]) for s in stats.values())
bins = range(0, min(mx, 200) + 5, 5)
for name, col in [("Light", "tab:green"), ("Basic", "tab:blue")]:
    axs[1].hist([min(c, 200) for c in stats[name]["cnt"]], bins=bins, alpha=0.5, color=col,
                label=f"{name}: 평균 {stats[name]['avg']:.1f}개, context {stats[name]['ctx']} 안 {stats[name]['fit'] * 100:.1f}%")
    axs[1].axvline(stats[name]["ctx"], color=col, ls=":")
axs[1].set_xlabel("리뷰 하나의 token 수 (val 리뷰 2,000개)"); axs[1].set_ylabel("리뷰 수"); axs[1].legend(fontsize=8)
axs[1].set_title("리뷰 하나가 몇 token이 되나 (점선 = context)"); axs[1].grid(alpha=0.3)
labs = ["글자당 token", "파라미터 (백만)", "학습 token (백만)"]
lv = [k["Light"][0], lbase["params"] / 1e6, lbase["tokens"][-1] / 1e6]
bv = [k["Basic"][0], base["params"] / 1e6, base["tokens"][-1] / 1e6]
xs = range(len(labs))
axs[2].bar([x - 0.2 for x in xs], lv, 0.4, color="tab:green", label="Light")
axs[2].bar([x + 0.2 for x in xs], bv, 0.4, color="tab:blue", label="Basic")
for x, a, b_ in zip(xs, lv, bv):
    axs[2].text(x - 0.2, a, f"{a:.2f}", ha="center", va="bottom", fontsize=8)
    axs[2].text(x + 0.2, b_, f"{b_:.2f}", ha="center", va="bottom", fontsize=8)
axs[2].set_xticks(list(xs)); axs[2].set_xticklabels(labs); axs[2].legend(); axs[2].grid(alpha=0.3, axis="y")
axs[2].set_title("규모 비교")
save(fig, "basic_e1_light_vs_basic.png")

# ---------------- E2 epoch ----------------
log("[E2] 10 epoch 한 번 학습 (Basic 기준은 2 epoch)")
e2 = load("basic_e2_epochs10")
bi = min(range(len(e2["val"])), key=lambda i: e2["val"][i])
log(f"  val 최저 {e2['val'][bi]:.3f} @ epoch {e2['epoch'][bi]:.1f} | 마지막 train {last(e2, 'train'):.3f}, val {last(e2):.3f}")
for ep in [2, 4, 6, 8, 10]:
    i = min(range(len(e2["epoch"])), key=lambda j: abs(e2["epoch"][j] - ep))
    log(f"   epoch {ep}: train {e2['train'][i]:.3f}  val {e2['val'][i]:.3f}  차이 {e2['val'][i] - e2['train'][i]:.3f}")
log(f"     생성: {e2['sample']!r}")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.plot(e2["epoch"], e2["train"], label="train loss", color="tab:blue")
ax.plot(e2["epoch"], e2["val"], label="val loss", color="tab:orange")
ax.axvline(e2["epoch"][bi], color="gray", ls=":", label=f"val 최저 (epoch {e2['epoch'][bi]:.1f})")
ax.axvline(2, color="tab:green", ls="--", lw=1, label="Basic 기준 (2 epoch)")
ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.grid(alpha=0.3); ax.legend()
ax.set_title("[Basic] epoch 수에 따른 train · val loss (10 epoch)")
save(fig, "basic_e2_epochs.png")

# ---------------- E5 context ----------------
log("[E5] context 128 (기준) vs 64, 같은 2 epoch")
t64 = load("basic_e5_T64")
for lab, r in [("128", base), ("64", t64)]:
    log(f"  context {lab}: val {last(r):.3f} | step {r['step'][-1]} | GPU {gpu_sec(r):.0f}초")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, x in zip(axs, ["tokens", "step"]):
    for lab, r, col in [("context 64", t64, "tab:red"), ("context 128", base, "tab:blue")]:
        curve(ax, r, x, "val", lab, color=col)
    xlabel(ax, x); ax.set_ylabel("val loss"); ax.grid(alpha=0.3); ax.legend()
axs[0].set_title("같은 학습 token 수로 보면"); axs[1].set_title("같은 업데이트(step) 수로 보면")
save(fig, "basic_e5_context.png")

# ---------------- E6 stride ----------------
log("[E6] stride 128 / 64 / 32 (같은 step 수)")
runs = [("stride 128 (겹침 0%)", base, "tab:blue"), ("stride 64 (겹침 50%)", load("basic_e6_stride_half"), "tab:orange"),
        ("stride 32 (겹침 75%)", load("basic_e6_stride_quarter"), "tab:red")]
for lab, r, _ in runs:
    log(f"  {lab}: train {last(r, 'train'):.3f} val {last(r):.3f} 차이 {last(r) - last(r, 'train'):.3f} | 지난 epoch {r['epoch'][-1]:.2f}")
compare("[Basic] stride에 따른 loss (같은 step 수)", "basic_e6_stride.png", runs, both=True)

# ---------------- E7 emb ----------------
log("[E7] emb_dim 96 / 192 / 288")
runs = [("emb 96", load("basic_e7_emb96"), "tab:green"), ("emb 192", base, "tab:blue"), ("emb 288", load("basic_e7_emb288"), "tab:red")]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for lab, r, col in runs:
    curve(axs[0], r, "tokens", "val", f"{lab} ({r['params']:,}개)", color=col)
    log(f"  {lab}: 파라미터 {r['params']:,} | val {last(r):.3f} | GPU {gpu_sec(r):.0f}초(평가 포함)")
xlabel(axs[0], "tokens"); axs[0].set_ylabel("val loss"); axs[0].grid(alpha=0.3); axs[0].legend(); axs[0].set_title("val loss")
axs[1].bar([l for l, _, _ in runs], [r["params"] / 1e6 for _, r, _ in runs], color=[c for _, _, c in runs])
axs[1].set_ylabel("파라미터 (백만 개)"); axs[1].set_title("파라미터 수"); axs[1].grid(alpha=0.3, axis="y")
save(fig, "basic_e7_emb.png")

# ---------------- E8 batch ----------------
log("[E8] batch 8 / 16 / 32 (같은 학습 token 수)")


def smooth(xs, k=20):
    return [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]


fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for lab, r, col, b in [("batch 8", load("basic_e8_batch8"), "tab:green", 8), ("batch 16", base, "tab:blue", 16),
                       ("batch 32", load("basic_e8_batch32"), "tab:red", 32)]:
    curve(axs[0], r, "tokens", "val", lab, color=col)
    tk = [(i + 1) * b * T / 1000 for i in range(len(r["batch_loss"]))]
    axs[1].plot(tk, r["batch_loss"], color=col, alpha=0.2)
    axs[1].plot(tk, smooth(r["batch_loss"]), color=col, label=f"{lab} (20 step 평균)")
    log(f"  {lab}: val {last(r):.3f} | step {r['step'][-1]}")
xlabel(axs[0], "tokens"); axs[0].set_ylabel("val loss"); axs[0].grid(alpha=0.3); axs[0].legend(); axs[0].set_title("val loss")
xlabel(axs[1], "tokens"); axs[1].set_ylabel("batch 하나의 loss"); axs[1].grid(alpha=0.3); axs[1].legend()
axs[1].set_title("step마다 loss가 얼마나 흔들리나")
save(fig, "basic_e8_batch.png")

# ---------------- B2 ----------------
log("[B2] 드롭아웃 0 vs 0.1, 학습 token 24,000개(약 4만 자), 40 epoch")
runs = [("드롭아웃 0", load("basic_b2_small_drop0"), "tab:red"), ("드롭아웃 0.1", load("basic_b2_small_drop01"), "tab:blue")]
for lab, r, _ in runs:
    i = min(range(len(r["val"])), key=lambda j: r["val"][j])
    log(f"  {lab}: val 최저 {r['val'][i]:.3f} @ epoch {r['epoch'][i]:.1f} → 마지막 {last(r):.3f} (올라간 양 {last(r) - r['val'][i]:.3f}) | 마지막 train {last(r, 'train'):.3f}")
compare("[Basic] 적은 데이터에서 드롭아웃 0 vs 0.1 (점선 = train)", "basic_b2_dropout.png", runs, x="epoch", both=True)

# ---------------- 드롭아웃 그리드 ----------------
log("[그리드] 드롭아웃 0 / 0.1 / 0.2 / 0.3 (전체 데이터, 2 epoch)")
grid = [("0", load("basic_grid_drop0")), ("0.1", base), ("0.2", load("basic_grid_drop02")), ("0.3", load("basic_grid_drop03"))]
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.bar([g for g, _ in grid], [last(r) for _, r in grid], color="tab:blue")
for i, (g, r) in enumerate(grid):
    ax.text(i, last(r), f"{last(r):.3f}", ha="center", va="bottom")
    log(f"  드롭아웃 {g}: val {last(r):.3f}")
ax.set_ylim(min(last(r) for _, r in grid) - 0.3, max(last(r) for _, r in grid) + 0.15)
ax.set_xlabel("drop_rate"); ax.set_ylabel("2 epoch 뒤 val loss"); ax.grid(alpha=0.3, axis="y")
ax.set_title(f"[Basic] 드롭아웃 비율별 val loss (seed 흔들림 {noise:.3f})")
save(fig, "basic_grid_dropout.png")

# ---------------- C ----------------
log("[C] 코잘 마스크 켬 vs 끔")
nm = load("basic_c_nomask")
for lab, r in [("마스크 켬", base), ("마스크 끔", nm)]:
    log(f"  {lab}: train {last(r, 'train'):.3f} val {last(r):.3f}")
    log(f"     생성: {r['sample']!r}")
compare("[Basic] 코잘 마스크를 끄면 (점선 = train)", "basic_c_mask.png",
        [("마스크 켬", base, "tab:blue"), ("마스크 끔", nm, "tab:red")], both=True,
        note="생성 문장\n켬: " + base["sample"][:28].replace("\n", " ") + "\n끔: " + nm["sample"][:28].replace("\n", " "))

# ---------------- D ----------------
log("[D] 어텐션 가중치 히트맵 (블록 1, 헤드 6개 평균), 학습 전 vs 후")
sent = "이 영화 정말 재밌다 배우 연기도 좋고"
ids = tok_b.encode(sent)
labels = [tok_b.decode([i]) for i in ids]
cfg = {**BASE, **BASIC_BASE}
fig, axs = plt.subplots(1, 2, figsize=(12, 5.4))
for ax, which, title in [(axs[0], "init", "학습 전"), (axs[1], "final", "학습 후 (2 epoch)")]:
    model = build_model(cfg).cpu()
    model.load_state_dict(torch.load(os.path.join(RES, f"basic_base_{which}.pt"), map_location="cpu"))
    model.eval()
    with torch.no_grad():
        x = torch.tensor([ids])
        h = model.tok_emb(x) + model.pos_emb(torch.arange(len(ids)))
        blk = model.trf_blocks[0]
        _, w = blk.att(blk.norm1(h), return_attention_weights=True)
    A = w[0].mean(0).numpy()
    im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(ids))); ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(ids))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("보는 대상 (키)"); ax.set_ylabel("보는 token (쿼리)"); ax.set_title(title)
    off = [A[i, :i + 1].max() for i in range(1, len(ids))]
    log(f"  {title}: token {len(ids)}개 {labels} | 행마다 가장 진한 칸의 평균 {sum(off) / len(off):.3f}")
fig.colorbar(im, ax=axs, shrink=0.8)
fig.savefig(os.path.join(OUT, "basic_d_heatmap.png"), dpi=120); plt.close(fig); log("  -> basic_d_heatmap.png")

# ---------------- H ----------------
log("[H] 헤드 1 / 2 / 3 / 6")
runs = [("헤드 1", load("basic_h_heads1"), "tab:green"), ("헤드 2", load("basic_h_heads2"), "tab:orange"),
        ("헤드 3", load("basic_h_heads3"), "tab:purple"), ("헤드 6", base, "tab:blue")]
for lab, r, _ in runs:
    log(f"  {lab}: val {last(r):.3f} | 파라미터 {r['params']:,}")
compare("[Basic] 헤드 수에 따른 val loss", "basic_h_heads.png", runs, note=f"seed 흔들림 {noise:.3f}")

# ---------------- S ----------------
log("[S] 4 epoch 연속 vs 2 epoch 후 이어서 학습")
S = load("basic_s_resume")
rs = S["resume_step"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for key, lab, col, ls in [("continuous", "멈추지 않고 4 epoch", "tab:gray", "-"),
                          ("resume_with_opt", "체크포인트: 모델 + 옵티마이저 상태", "tab:blue", "--"),
                          ("resume_new_opt", "체크포인트: 모델만 (새 AdamW)", "tab:red", "-")]:
    r = S["runs"][key]
    for ax in axs:
        ax.plot(r["step"], r["val"], color=col, ls=ls, label=lab)
    bl = r["batch_loss"]
    log(f"  {lab}: 마지막 val {r['val'][-1]:.3f} | 이어서 첫 20 step batch loss 평균 {sum(bl[rs:rs + 20]) / 20:.3f}")
for ax in axs:
    ax.axvline(rs, color="k", ls=":", lw=1); ax.set_xlabel("step"); ax.set_ylabel("val loss"); ax.grid(alpha=0.3)
axs[0].legend(fontsize=8); axs[0].set_title("전체 (세로 점선 = 이어서 시작)")
axs[1].set_xlim(rs - 60, rs + 300)
ys = [v for kk in S["runs"] for s, v in zip(S["runs"][kk]["step"], S["runs"][kk]["val"]) if rs - 60 <= s <= rs + 300]
axs[1].set_ylim(min(ys) - 0.02, max(ys) + 0.02); axs[1].set_title("이어서 시작한 부분 확대")
save(fig, "basic_s_resume.png")

# ---------------- W ----------------
log("[W] 가중치 따로 vs 묶기")
wt, wt2 = load("basic_w_tied"), load("basic_w_tied_init")
for lab, r in [("따로", base), ("묶기 (임베딩 초기값)", wt), ("묶기 (출력 층 초기값)", wt2)]:
    log(f"  {lab}: 파라미터 {r['params']:,} | 시작 val {r['val'][0]:.2f} | 마지막 val {last(r):.3f}")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for ax in axs:
    for lab, r, col in [(f"따로 ({base['params']:,}개)", base, "tab:blue"),
                        (f"묶기, 임베딩 초기값 ({wt['params']:,}개)", wt, "tab:red"),
                        (f"묶기, 출력 층 초기값 ({wt2['params']:,}개)", wt2, "tab:orange")]:
        curve(ax, r, "tokens", "val", lab, color=col)
    xlabel(ax, "tokens"); ax.set_ylabel("val loss"); ax.grid(alpha=0.3)
axs[0].set_yscale("log"); axs[0].yaxis.set_major_formatter(PLAIN); axs[0].yaxis.set_minor_formatter(PLAIN)
axs[0].legend(fontsize=8); axs[0].set_title("전체 (세로축 로그 눈금)")
lo = min(last(base), last(wt), last(wt2))
axs[1].set_ylim(lo - 0.3, lo + 2.5); axs[1].set_title("끝부분 확대")
save(fig, "basic_w_tie.png")

# ---------------- L ----------------
log("[L] 학습률 1e-4 / 3e-4 / 1e-3")
runs = [("lr 1e-4", load("basic_l_lr1e-4"), "tab:green"), ("lr 3e-4 (기준)", base, "tab:blue"), ("lr 1e-3", load("basic_l_lr1e-3"), "tab:red")]
for lab, r, _ in runs:
    log(f"  {lab}: train {last(r, 'train'):.3f} val {last(r):.3f}")
compare("[Basic] AdamW 학습률에 따른 loss (점선 = train)", "basic_l_lr.png", runs, both=True)

# ---------------- O ----------------
log("[O] AdamW vs SGD")
O = [("AdamW lr 3e-4", base, "tab:blue"), ("AdamW lr 1e-3", load("basic_l_lr1e-3"), "navy"),
     ("SGD lr 0.01", load("basic_o_sgd_lr0.01"), "#f4a582"), ("SGD lr 0.1", load("basic_o_sgd_lr0.1"), "#d6604d"),
     ("SGD lr 1.0", load("basic_o_sgd_lr1"), "#b2182b"),
     ("SGD+모멘텀 lr 0.01", load("basic_o_sgdm_lr0.01"), "#92c5de"), ("SGD+모멘텀 lr 0.1", load("basic_o_sgdm_lr0.1"), "#4393c3")]
for lab, r, _ in O:
    ch = r["change"]
    log(f"  {lab}: val {last(r):.3f} | 바뀐 비율 tok_emb {ch['tok_emb']:.4f} pos_emb {ch['pos_emb']:.4f} "
        f"blocks {ch['trf_blocks']:.4f} out_head {ch['out_head']:.4f}")
best_sgd = min(O[2:], key=lambda o: last(o[1]))
best_adam = min(O[:2], key=lambda o: last(o[1]))
log(f"  가장 좋은 SGD: {best_sgd[0]} (val {last(best_sgd[1]):.3f}) | 가장 좋은 AdamW: {best_adam[0]} (val {last(best_adam[1]):.3f})")
freq = Counter(tokens_b["train"])
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for lab, r, col in O:
    curve(axs[0], r, "tokens", "val", lab, color=col)
xlabel(axs[0], "tokens"); axs[0].set_ylabel("val loss"); axs[0].grid(alpha=0.3); axs[0].legend(fontsize=8)
axs[0].set_title("val loss")
for lab, r, col in [best_adam, best_sgd]:
    xs, ys = [], []
    for t, d in enumerate(r["emb_row_change"]):
        if freq[t] > 0:
            xs.append(freq[t]); ys.append(d)
    axs[1].scatter(xs, ys, s=6, alpha=0.5, color=col, label=lab)
    rare = [d for t, d in enumerate(r["emb_row_change"]) if 0 < freq[t] <= 10]
    common = [d for t, d in enumerate(r["emb_row_change"]) if freq[t] >= 500]
    log(f"  {lab}: 임베딩 행 변화 | 10번 이하 token {len(rare)}개 평균 {sum(rare) / max(len(rare), 1):.4f} | "
        f"500번 이상 {len(common)}개 평균 {sum(common) / len(common):.4f} | 비율 {sum(rare) / max(len(rare), 1) / (sum(common) / len(common)):.2f}")
axs[1].set_xscale("log"); axs[1].set_yscale("log")
axs[1].xaxis.set_major_formatter(PLAIN); axs[1].yaxis.set_major_formatter(PLAIN)
axs[1].set_xlabel("학습 데이터에서 token이 나온 횟수"); axs[1].set_ylabel("토큰 임베딩 행이 바뀐 크기 ||Δ||")
axs[1].grid(alpha=0.3); axs[1].legend(); axs[1].set_title("자주 / 드물게 나오는 token의 임베딩 변화")
save(fig, "basic_o_optimizer.png")

# ---------------- Light vs Basic: 실험마다 효과 크기 ----------------
log("[비교] 실험마다 기준 대비 val loss 변화 (음수 = 좋아짐), Light vs Basic")
pairs = [  # (라벨, Light 결과 이름, Basic 결과 이름)
    ("context 128→64", "CTX", "basic_e5_T64"),
    ("stride 절반", "e6_stride_half", "basic_e6_stride_half"),
    ("emb 작게", "e7_emb64", "basic_e7_emb96"),
    ("emb 크게", "e7_emb192", "basic_e7_emb288"),
    ("batch 2배", "e8_batch16", "basic_e8_batch32"),
    ("드롭아웃 0", "grid_drop0", "basic_grid_drop0"),
    ("드롭아웃 0.3", "grid_drop03", "basic_grid_drop03"),
    ("헤드 1개", "h_heads1", "basic_h_heads1"),
    ("가중치 묶기", "w_tied_init", "basic_w_tied_init"),
    ("lr 1e-3", "l_lr1e-3", "basic_l_lr1e-3"),
    ("lr 1e-4", "l_lr1e-4", "basic_l_lr1e-4"),
    ("가장 좋은 SGD", None, None),
]
lnoise = max(last(L(n)) for n in ["e5_T64", "seed_456", "seed_789"]) - min(last(L(n)) for n in ["e5_T64", "seed_456", "seed_789"])
lsgd = min(last(L(n)) for n in ["o_sgd_lr0.01", "o_sgd_lr0.1", "o_sgd_lr1", "o_sgdm_lr0.01", "o_sgdm_lr0.1"])
bsgd = last(best_sgd[1])
labs, dl, db = [], [], []
for lab, ln, bn in pairs:
    a = (last(lbase) - last(L("e5_T128"))) if ln == "CTX" else (lsgd if ln is None else last(L(ln))) - last(lbase)
    b_ = (bsgd if bn is None else last(load(bn))) - last(base)
    labs.append(lab); dl.append(a); db.append(b_)
    log(f"  {lab:14s} Light {a:+.3f} | Basic {b_:+.3f}")
log(f"  seed 흔들림: Light {lnoise:.3f} | Basic {noise:.3f}")
fig, ax = plt.subplots(figsize=(12, 5))
xs = range(len(labs))
ax.bar([x - 0.2 for x in xs], dl, 0.4, color="tab:green", label="Light")
ax.bar([x + 0.2 for x in xs], db, 0.4, color="tab:blue", label="Basic")
ax.axhspan(-max(noise, lnoise), max(noise, lnoise), color="gray", alpha=0.2, label="seed 흔들림 범위")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(list(xs)); ax.set_xticklabels(labs, rotation=30, ha="right")
ax.set_ylabel("기준 대비 val loss 변화 (아래 = 좋아짐)"); ax.grid(alpha=0.3, axis="y"); ax.legend()
ax.set_title("같은 실험이 Light와 Basic에서 얼마나 효과가 있었나")
save(fig, "basic_vs_light_effects.png")

open(os.path.join(OUT, "basic_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("saved basic_summary.txt")
