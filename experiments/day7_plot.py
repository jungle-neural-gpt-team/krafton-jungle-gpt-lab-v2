# Day 7 실험 그래프: 실험 하나당 그림 한 장 (experiments/day7_*.png)과 숫자 요약(day7_summary.txt)
import sys, os, json, math
from collections import Counter
sys.path.insert(0, os.path.dirname(__file__))
import torch
from day7_common import RES, BASE, load, get_tokens, get_tokenizer, build_model
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

from matplotlib.ticker import FuncFormatter
PLAIN = FuncFormatter(lambda v, _: f"{v:g}")      # 로그 축 눈금을 10^-1 대신 0.1처럼 적는다 (한글 폰트에 수학 마이너스가 없음)
OUT = os.path.dirname(__file__)
T = 64
BASE_RUN = f"e5_T{T}"
lines = []


def log(s=""):
    print(s); lines.append(s)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=120)
    plt.close(fig)
    log(f"  -> {name}")


def last(r, key="val"):
    return r[key][-1]


def curve(ax, r, x="tokens", key="val", label=None, **kw):
    xs = [v / 1000 for v in r[x]] if x == "tokens" else r[x]
    ax.plot(xs, r[key], label=label, **kw)


def xlabel(ax, x):
    ax.set_xlabel({"tokens": "학습한 token 수 (천 개)", "epoch": "epoch", "step": "step"}[x])


def compare(title, fname, runs, x="tokens", both=False, note=None):
    """runs: [(라벨, 결과, 색)]  val loss(점선 = train loss) 곡선 비교."""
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


base = load(BASE_RUN)

# ---------------- 우연한 차이 (seed) ----------------
log("[seed] 기준 설정을 seed만 바꿔 3번")
seeds = [("seed 123", base, "tab:blue"), ("seed 456", load("seed_456"), "tab:orange"), ("seed 789", load("seed_789"), "tab:green")]
vals = [last(r) for _, r, _ in seeds]
noise = max(vals) - min(vals)
for lab, r, _ in seeds:
    log(f"  {lab}: val {last(r):.3f}")
log(f"  흔들림(최대-최소) = {noise:.3f}  → 이보다 작은 차이는 '차이 없음'")
compare("seed만 바꿨을 때 val loss가 얼마나 흔들리나", "day7_seed.png", seeds,
        note=f"마지막 val loss 차이 최대 {noise:.3f}")

# ---------------- E1 규모 ----------------
log("[E1] Smoke(vocab 300, context 32) vs Light(vocab 1000, context 64)")
smoke = load("e1_smoke")
tl, ts = get_tokens("light"), get_tokens("smoke")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for lab, r, d, col in [("Smoke", smoke, ts, "tab:red"), ("Light", base, tl, "tab:blue")]:
    k_val = len(d["val"]) / d["val_chars"]          # 글자 1개당 token 수
    k_tr = len(d["train"]) / d["train_chars"]
    axs[0].plot(r["step"], [v * k_val for v in r["val"]], color=col, label=f"{lab} val")
    axs[0].plot(r["step"], [v * k_tr for v in r["train"]], color=col, ls="--", alpha=0.7, label=f"{lab} train")
    i800 = min(range(len(r["step"])), key=lambda j: abs(r["step"][j] - 800))
    log(f"  {lab}: step {r['step'][i800]}에서 글자당 val {r['val'][i800] * k_val:.3f} | 5 epoch = {r['step'][-1]} step")
    log(f"  {lab}: 파라미터 {r['params']:,} | token/글자 {k_val:.2f} | val loss(token당) {last(r):.3f} | "
        f"글자당 {last(r) * k_val:.3f} | 시작 token당 {r['val'][0]:.2f} (ln V = {math.log(300 if r['config']['scale'] == 'smoke' else 1000):.2f})")
    log(f"     생성: {r['sample']!r}")
axs[0].axvline(800, color="gray", ls=":", lw=1)
axs[0].set_xlabel("step (둘 다 5 epoch, 점선 = Light의 마지막 800 step)"); axs[0].set_ylabel("글자 1개당 loss")
axs[0].grid(alpha=0.3); axs[0].legend(fontsize=8)
axs[0].set_title("글자 1개당 loss (vocab이 달라도 비교 가능)")
axs[1].bar(["Smoke", "Light"], [smoke["params"], base["params"]], color=["tab:red", "tab:blue"])
for i, v in enumerate([smoke["params"], base["params"]]):
    axs[1].text(i, v, f"{v:,}", ha="center", va="bottom")
axs[1].set_title("파라미터 수"); axs[1].grid(alpha=0.3, axis="y")
save(fig, "day7_e1_scale.png")

# ---------------- E2 epoch 수 ----------------
log("[E2] 20 epoch 한 번 학습, epoch마다 끊어 보기")
e2 = load("e2_epochs20")
best_i = min(range(len(e2["val"])), key=lambda i: e2["val"][i])
log(f"  val 최저 {e2['val'][best_i]:.3f} @ epoch {e2['epoch'][best_i]:.1f} | 마지막 train {last(e2, 'train'):.3f}, val {last(e2):.3f}")
for ep in [5, 10, 15, 20]:
    i = min(range(len(e2["epoch"])), key=lambda j: abs(e2["epoch"][j] - ep))
    log(f"   epoch {ep}: train {e2['train'][i]:.3f}  val {e2['val'][i]:.3f}  차이 {e2['val'][i] - e2['train'][i]:.3f}")
log(f"     생성: {e2['sample']!r}")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.plot(e2["epoch"], e2["train"], label="train loss", color="tab:blue")
ax.plot(e2["epoch"], e2["val"], label="val loss", color="tab:orange")
ax.axvline(e2["epoch"][best_i], color="gray", ls=":", label=f"val 최저 (epoch {e2['epoch'][best_i]:.1f})")
ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.grid(alpha=0.3); ax.legend()
ax.set_title("epoch 수에 따른 train · val loss (20 epoch)")
save(fig, "day7_e2_epochs.png")

# ---------------- E5 context ----------------
log("[E5] context 64 vs 128 (같은 5 epoch = 같은 학습 token 수)")
t128 = load("e5_T128")
tm = json.load(open(os.path.join(RES, "timing.json"))) if os.path.exists(os.path.join(RES, "timing.json")) else {}
for lab, r in [("64", base), ("128", t128)]:
    log(f"  context {lab}: val {last(r):.3f} | step 수 {r['step'][-1]} | 1 step {tm.get('context ' + lab, float('nan')):.1f}ms")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, x in zip(axs, ["tokens", "step"]):
    for lab, r, col in [("context 64", base, "tab:blue"), ("context 128", t128, "tab:red")]:
        curve(ax, r, x, "val", lab, color=col)
    xlabel(ax, x); ax.set_ylabel("val loss"); ax.grid(alpha=0.3); ax.legend()
axs[0].set_title("같은 학습 token 수로 보면"); axs[1].set_title("같은 업데이트(step) 수로 보면")
save(fig, "day7_e5_context.png")

# ---------------- E6 stride ----------------
log("[E6] stride 64 / 32 / 16 (같은 step 수)")
runs = [("stride 64 (겹침 0%)", base, "tab:blue"), ("stride 32 (겹침 50%)", load("e6_stride_half"), "tab:orange"),
        ("stride 16 (겹침 75%)", load("e6_stride_quarter"), "tab:red")]
for lab, r, _ in runs:
    log(f"  {lab}: train {last(r, 'train'):.3f} val {last(r):.3f} 차이 {last(r) - last(r, 'train'):.3f} | 샘플 {r['steps_per_epoch'] * 8}개, 지난 epoch {r['epoch'][-1]:.1f}")
compare("stride에 따른 loss (같은 step 수 = 같은 학습 token 수)", "day7_e6_stride.png", runs, both=True)

# ---------------- E7 emb_dim ----------------
log("[E7] emb_dim 64 / 128 / 192")
runs = [("emb 64", load("e7_emb64"), "tab:green"), ("emb 128", base, "tab:blue"), ("emb 192", load("e7_emb192"), "tab:red")]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for lab, r, col in runs:
    curve(axs[0], r, "tokens", "val", f"{lab} ({r['params']:,}개)", color=col)
    log(f"  {lab}: 파라미터 {r['params']:,} | val {last(r):.3f} | 1 step {tm.get(lab, float('nan')):.1f}ms")
xlabel(axs[0], "tokens"); axs[0].set_ylabel("val loss"); axs[0].grid(alpha=0.3); axs[0].legend(); axs[0].set_title("val loss")
labs = [l for l, _, _ in runs]
axs[1].bar(labs, [tm.get(l, 0) for l in labs], color=[c for _, _, c in runs])
axs[1].set_ylabel("1 step 시간 (ms, CPU 2코어)"); axs[1].set_title("학습 1 step 시간"); axs[1].grid(alpha=0.3, axis="y")
save(fig, "day7_e7_emb.png")

# ---------------- E8 batch ----------------
log("[E8] batch 8 vs 16 (같은 학습 token 수)")
b16 = load("e8_batch16")


def smooth(xs, k=20):
    return [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]


fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for lab, r, col, B in [("batch 8", base, "tab:blue", 8), ("batch 16", b16, "tab:red", 16)]:
    curve(axs[0], r, "tokens", "val", lab, color=col)
    tok = [(i + 1) * B * T / 1000 for i in range(len(r["batch_loss"]))]
    axs[1].plot(tok, r["batch_loss"], color=col, alpha=0.25)
    axs[1].plot(tok, smooth(r["batch_loss"]), color=col, label=f"{lab} (20 step 평균)")
    log(f"  {lab}: val {last(r):.3f} | step {r['step'][-1]} | 1 step {tm.get(lab, float('nan')):.1f}ms")
xlabel(axs[0], "tokens"); axs[0].set_ylabel("val loss"); axs[0].grid(alpha=0.3); axs[0].legend(); axs[0].set_title("val loss")
xlabel(axs[1], "tokens"); axs[1].set_ylabel("batch 하나의 loss"); axs[1].grid(alpha=0.3); axs[1].legend()
axs[1].set_title("step마다 loss가 얼마나 흔들리나 (연한 선 = 그 step의 batch loss)")
save(fig, "day7_e8_batch.png")

# ---------------- B2 드롭아웃 (적은 데이터) ----------------
log("[B2] 드롭아웃 0 vs 0.1, 학습 텍스트 약 2만 자, 30 epoch")
runs = [("드롭아웃 0", load("b2_small_drop0"), "tab:red"), ("드롭아웃 0.1", load("b2_small_drop01"), "tab:blue")]
for lab, r, _ in runs:
    i = min(range(len(r["val"])), key=lambda j: r["val"][j])
    log(f"  {lab}: val 최저 {r['val'][i]:.3f} @ epoch {r['epoch'][i]:.1f} → 마지막 {last(r):.3f} (올라간 양 {last(r) - r['val'][i]:.3f}) | 마지막 train {last(r, 'train'):.3f}")
compare("적은 데이터에서 드롭아웃 0 vs 0.1 (점선 = train)", "day7_b2_dropout.png", runs, x="epoch", both=True)

# ---------------- 드롭아웃 그리드 ----------------
log("[그리드] 드롭아웃 0 / 0.1 / 0.2 / 0.3 (10만 자)")
grid = [("0", load("grid_drop0")), ("0.1", base), ("0.2", load("grid_drop02")), ("0.3", load("grid_drop03"))]
fig, ax = plt.subplots(figsize=(7, 4.4))
ax.bar([g for g, _ in grid], [last(r) for _, r in grid], color="tab:blue")
for i, (g, r) in enumerate(grid):
    ax.text(i, last(r), f"{last(r):.3f}", ha="center", va="bottom")
    log(f"  드롭아웃 {g}: val {last(r):.3f}")
lo = min(last(r) for _, r in grid)
ax.set_ylim(lo - 0.3, max(last(r) for _, r in grid) + 0.15)
ax.set_xlabel("drop_rate"); ax.set_ylabel("5 epoch 뒤 val loss"); ax.grid(alpha=0.3, axis="y")
ax.set_title(f"드롭아웃 비율별 val loss (seed 흔들림 {noise:.3f})")
save(fig, "day7_grid_dropout.png")

# ---------------- C 코잘 마스크 ----------------
log("[C] 코잘 마스크 켬 vs 끔")
nm = load("c_nomask")
for lab, r in [("마스크 켬", base), ("마스크 끔", nm)]:
    log(f"  {lab}: train {last(r, 'train'):.3f} val {last(r):.3f}")
    log(f"     생성: {r['sample']!r}")
compare("코잘 마스크를 끄면 (점선 = train)", "day7_c_mask.png",
        [("마스크 켬", base, "tab:blue"), ("마스크 끔", nm, "tab:red")], both=True,
        note="생성 문장\n켬: " + base["sample"][:28].replace("\n", " ") + "\n끔: " + nm["sample"][:28].replace("\n", " "))

# ---------------- D 어텐션 히트맵 ----------------
log("[D] 어텐션 가중치 히트맵 (블록 1, 헤드 4개 평균), 학습 전 vs 후")
tok = get_tokenizer("light")
sent = "이 영화 정말 재밌다 배우 연기도 좋고"
ids = tok.encode(sent)
labels = [tok.decode([i]) for i in ids]
cfg = {**BASE, "T": T}
fig, axs = plt.subplots(1, 2, figsize=(12, 5.4))
for ax, which, title in [(axs[0], "init", "학습 전"), (axs[1], "final", "학습 후 (5 epoch)")]:
    model = build_model(cfg)
    model.load_state_dict(torch.load(os.path.join(RES, f"{BASE_RUN}_{which}.pt"), map_location="cpu"))
    model.eval()
    with torch.no_grad():
        x = torch.tensor([ids])
        h = model.tok_emb(x) + model.pos_emb(torch.arange(len(ids)))
        blk = model.trf_blocks[0]
        _, w = blk.att(blk.norm1(h), return_attention_weights=True)      # (1, H, T, T)
    A = w[0].mean(0).numpy()
    im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(ids))); ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(ids))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("보는 대상 (키)"); ax.set_ylabel("보는 token (쿼리)"); ax.set_title(title)
    off = [A[i, :i + 1].max() for i in range(1, len(ids))]
    log(f"  {title}: 행마다 가장 진한 칸의 평균 {sum(off) / len(off):.3f}")
fig.colorbar(im, ax=axs, shrink=0.8)
fig.savefig(os.path.join(OUT, "day7_d_heatmap.png"), dpi=120); plt.close(fig); log("  -> day7_d_heatmap.png")

# ---------------- H 헤드 수 ----------------
log("[H] 헤드 1 / 2 / 4")
runs = [("헤드 1", load("h_heads1"), "tab:green"), ("헤드 2", load("h_heads2"), "tab:orange"), ("헤드 4", base, "tab:blue")]
for lab, r, _ in runs:
    log(f"  {lab}: val {last(r):.3f} | 파라미터 {r['params']:,}")
compare("멀티 헤드 어텐션의 헤드 수에 따른 val loss", "day7_h_heads.png", runs, note=f"seed 흔들림 {noise:.3f}")

# ---------------- S 옵티마이저 상태 저장 ----------------
log("[S] 10 epoch 연속 vs 5 epoch 후 이어서 학습")
S = load("s_resume")
rs = S["resume_step"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for key, lab, col, ls in [("continuous", "멈추지 않고 10 epoch", "tab:gray", "-"),
                          ("resume_with_opt", "체크포인트: 모델 + 옵티마이저 상태", "tab:blue", "--"),
                          ("resume_new_opt", "체크포인트: 모델만 (새 AdamW)", "tab:red", "-")]:
    r = S["runs"][key]
    for ax in axs:
        ax.plot(r["step"], r["val"], color=col, ls=ls, label=lab)
    bl = r["batch_loss"]
    log(f"  {lab}: 마지막 val {r['val'][-1]:.3f} | 이어서 첫 20 step batch loss 평균 {sum(bl[rs:rs + 20]) / 20:.3f}")
for ax in axs:
    ax.axvline(rs, color="k", ls=":", lw=1); ax.set_xlabel("step"); ax.set_ylabel("val loss"); ax.grid(alpha=0.3)
axs[0].legend(fontsize=8); axs[0].set_title("전체 (점선 세로줄 = 체크포인트에서 이어서 시작)")
axs[1].set_xlim(rs - 60, rs + 300)
ys = [v for k in S["runs"] for s, v in zip(S["runs"][k]["step"], S["runs"][k]["val"]) if rs - 60 <= s <= rs + 300]
axs[1].set_ylim(min(ys) - 0.02, max(ys) + 0.02); axs[1].set_title("이어서 시작한 부분 확대")
save(fig, "day7_s_resume.png")

# ---------------- W 가중치 묶기 ----------------
log("[W] 가중치 따로 vs 묶기")
wt, wt2 = load("w_tied"), load("w_tied_init")
for lab, r in [("따로", base), ("묶기 (임베딩 초기값)", wt), ("묶기 (출력 층 초기값)", wt2)]:
    log(f"  {lab}: 파라미터 {r['params']:,} | 시작 val {r['val'][0]:.2f} | 마지막 val {last(r):.3f}")
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for ax in axs:
    for lab, r, col in [(f"따로 ({base['params']:,}개)", base, "tab:blue"),
                        (f"묶기, 임베딩 초기값 N(0,1) ({wt['params']:,}개)", wt, "tab:red"),
                        (f"묶기, 출력 층 초기값 ({wt2['params']:,}개)", wt2, "tab:orange")]:
        curve(ax, r, "tokens", "val", lab, color=col)
    xlabel(ax, "tokens"); ax.set_ylabel("val loss"); ax.grid(alpha=0.3)
axs[0].set_yscale("log"); axs[0].yaxis.set_major_formatter(PLAIN); axs[0].yaxis.set_minor_formatter(PLAIN); axs[0].legend(fontsize=8); axs[0].set_title("전체 (세로축 로그 눈금)")
axs[1].set_ylim(5.2, 7.3); axs[1].set_title("loss 5.2~7.3 확대")
save(fig, "day7_w_tie.png")

# ---------------- L 학습률 ----------------
log("[L] 학습률 1e-4 / 3e-4 / 1e-3")
runs = [("lr 1e-4", load("l_lr1e-4"), "tab:green"), ("lr 3e-4 (기준)", base, "tab:blue"), ("lr 1e-3", load("l_lr1e-3"), "tab:red")]
for lab, r, _ in runs:
    log(f"  {lab}: train {last(r, 'train'):.3f} val {last(r):.3f}")
compare("AdamW 학습률에 따른 loss (점선 = train)", "day7_l_lr.png", runs, both=True)

# ---------------- O AdamW vs SGD ----------------
log("[O] AdamW vs SGD")
O = [("AdamW lr 3e-4", base, "tab:blue"), ("AdamW lr 1e-3", load("l_lr1e-3"), "navy"),
     ("SGD lr 0.01", load("o_sgd_lr0.01"), "#f4a582"), ("SGD lr 0.1", load("o_sgd_lr0.1"), "#d6604d"),
     ("SGD lr 1.0", load("o_sgd_lr1"), "#b2182b"),
     ("SGD+모멘텀 lr 0.01", load("o_sgdm_lr0.01"), "#92c5de"), ("SGD+모멘텀 lr 0.1", load("o_sgdm_lr0.1"), "#4393c3")]
for lab, r, _ in O:
    ch = r["change"]
    log(f"  {lab}: val {last(r):.3f} | 바뀐 비율 tok_emb {ch['tok_emb']:.4f} pos_emb {ch['pos_emb']:.4f} "
        f"blocks {ch['trf_blocks']:.4f} out_head {ch['out_head']:.4f}")
best_sgd = min(O[2:], key=lambda o: last(o[1]))
best_adam = min(O[:2], key=lambda o: last(o[1]))
log(f"  가장 좋은 SGD: {best_sgd[0]} (val {last(best_sgd[1]):.3f})")
freq = Counter(tl["train"])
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
    log(f"  {lab}: 임베딩 행 변화 | 10번 이하 나온 token {len(rare)}개 평균 {sum(rare) / len(rare):.4f} | "
        f"500번 이상 {len(common)}개 평균 {sum(common) / len(common):.4f} | 비율 {sum(rare) / len(rare) / (sum(common) / len(common)):.2f}")
axs[1].set_xscale("log"); axs[1].set_yscale("log")
axs[1].xaxis.set_major_formatter(PLAIN); axs[1].yaxis.set_major_formatter(PLAIN)
axs[1].set_xlabel("학습 데이터에서 token이 나온 횟수"); axs[1].set_ylabel("토큰 임베딩 행이 바뀐 크기 ||Δ||")
axs[1].grid(alpha=0.3); axs[1].legend(); axs[1].set_title("자주 / 드물게 나오는 token의 임베딩이 얼마나 바뀌었나")
save(fig, "day7_o_optimizer.png")

open(os.path.join(OUT, "day7_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("saved day7_summary.txt")
