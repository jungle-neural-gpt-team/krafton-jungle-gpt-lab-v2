# 학습하면 어텐션이 보는 곳이 달라지는가: 최종 파운데이션 모델의 헤드를 하나씩 본다 (학습 없음)
#   학습 전 = 같은 구조를 같은 seed로 막 만든 모델, 학습 후 = 최종 파운데이션 모델 (best_A_drop0.4_epochs30.pt)
#   1) 검증 텍스트에서 헤드마다 "어디를 보는가" 점수: 바로 앞 token / 지금 리뷰 안 / 가장 진한 칸 / 평균 거리
#      검증 텍스트는 리뷰가 줄바꿈으로 이어져 있어서, 128 token 한 조각에 리뷰가 여러 개 들어 있다
#   2) 역할이 가장 뚜렷한 헤드 3개를 예시 문장으로 학습 전과 나란히 그린다
#   python experiments/4_pretraining/attention_heads.py
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from finetune_common import ROOT, VOCAB_PATH, load_foundation
from pretrain_common import build_model
from src.bpe import BPETokenizer

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "plots", "basic")
TXT = os.path.join(HERE, "results", "attention_heads.txt")
lines = []


def say(s):
    print(s, flush=True); lines.append(s)


trained, cfg = load_foundation()
init = build_model(cfg).cpu()                     # 같은 구조, 같은 seed로 만든 학습 전 모델
trained.eval(); init.eval()
tok = BPETokenizer().load(VOCAB_PATH)
L, H, T = cfg["layers"], cfg["heads"], cfg["T"]


@torch.no_grad()
def attention(model, ids):
    """블록마다 어텐션 가중치 (블록 수, 헤드 수, T, T). 모델의 forward와 같은 순서로 블록을 지나간다."""
    x = torch.tensor([ids])
    h = model.tok_emb(x) + model.pos_emb(torch.arange(len(ids)))
    out = []
    for blk in model.trf_blocks:
        _, w = blk.att(blk.norm1(h), return_attention_weights=True)
        out.append(w[0])
        h = blk(h)
    return torch.stack(out)


# 1) 검증 리뷰 전체에서 헤드마다 점수 (위치 4 이상만 평균: 앞 token이 몇 개 없는 위치는 고르게 볼 수가 없어서 뺀다)
val = open(os.path.join(ROOT, "data", "nsmc_lm_val.txt"), encoding="utf-8").read()[:40_000]
ids_all = tok.encode(val)
chunks = [ids_all[i:i + T] for i in range(0, len(ids_all) - T, T)][:40]
KEYS = [("prev", "바로 앞 token"), ("same", "지금 리뷰 안"), ("peak", "가장 진한 칸"), ("dist", "평균 거리 (token 수)")]


def review_start(ids):
    """위치마다 지금 리뷰가 시작한 위치 (마지막 줄바꿈 token 다음)."""
    start, cur = [], 0
    for j, i in enumerate(ids):
        start.append(cur)
        if "\n" in tok.decode([i]):
            cur = j + 1
    return torch.tensor(start)


def head_scores(model):
    acc = {k: torch.zeros(L, H) for k, _ in KEYS}
    n = 0
    for ids in chunks:
        A = attention(model, ids)                          # (L, H, T, T)
        t = torch.arange(4, T)
        acc["prev"] += A[:, :, t, t - 1].sum(-1)
        st = review_start(ids)[t]                                                 # (위치,)
        inside = (torch.arange(T)[None, :] >= st[:, None]).float()                # (위치, 키) 지금 리뷰 안이면 1
        acc["same"] += (A[:, :, t, :] * inside).sum(-1).sum(-1)
        acc["peak"] += A[:, :, t, :].max(-1).values.sum(-1)
        dist = (t[:, None] - torch.arange(T)[None, :]).clamp(min=0).float()     # (위치, 키) 거리, 미래는 0
        acc["dist"] += (A[:, :, t, :] * dist).sum(-1).sum(-1)
        n += len(t)
    return {k: v / n for k, v in acc.items()}


S = {"학습 전": head_scores(init), "학습 후": head_scores(trained)}
say(f"검증 텍스트 {len(chunks)}조각 × {T} token, 위치 4~{T - 1}의 평균")
base_same, n0 = 0.0, 0                                 # 모든 token을 고르게 볼 때 '지금 리뷰 안' 비율
for ids in chunks:
    t = torch.arange(4, T); st = review_start(ids)[t]
    base_same += ((t - st + 1).float() / (t + 1).float()).sum().item(); n0 += len(t)
say(f"고르게 볼 때 기준값: 지금 리뷰 안 {base_same / n0:.2f}, 바로 앞 token {(1 / (torch.arange(4, T) + 1).float()).mean():.3f}")
for k, lab in KEYS:
    say(f"\n[{lab}] 블록 × 헤드")
    for when in S:
        say(f"  {when}")
        for l in range(L):
            say(f"    블록 {l + 1}: " + "  ".join(f"{v:6.2f}" for v in S[when][k][l].tolist()))

# 그림 1: 헤드마다 점수 지도 (위: 학습 전, 아래: 학습 후)
fig, axes = plt.subplots(2, 4, figsize=(20, 7.5), gridspec_kw={"wspace": 0.45})
for c, (k, lab) in enumerate(KEYS):
    vmax = max(float(S[w][k].max()) for w in S)
    for r, when in enumerate(S):
        M = S[when][k].numpy()
        ax = axes[r, c]
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=vmax)
        for l in range(L):
            for hh in range(H):
                ax.text(hh, l, f"{M[l, hh]:.2f}" if k != "dist" else f"{M[l, hh]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if M[l, hh] > vmax * 0.6 else "black")
        ax.set_xticks(range(H)); ax.set_xticklabels([f"헤드{i + 1}" for i in range(H)], fontsize=8)
        ax.set_yticks(range(L)); ax.set_yticklabels([f"블록{i + 1}" for i in range(L)], fontsize=9)
        ax.set_title(f"{when}: {lab}", fontsize=11)
    fig.colorbar(im, ax=axes[:, c], shrink=0.6)
fig.suptitle("헤드마다 어디를 보는가 (검증 리뷰 전체 평균). 값 = 그곳에 준 어텐션 비율, 평균 거리 = 몇 token 앞을 보는가", fontsize=12)
fig.savefig(os.path.join(OUT, "attention_heads_scores.png"), dpi=120, bbox_inches="tight"); plt.close(fig)
say("-> attention_heads_scores.png")

# 2) 역할이 가장 뚜렷한 헤드 3개: 바로 앞 token, 첫 token, 먼 곳(평균 거리)을 학습 후에 가장 많이 보는 헤드
picks = []
for k, lab in [("prev", "바로 앞 token을 가장 많이 보는 헤드"), ("same", "지금 리뷰 안을 가장 많이 보는 헤드"), ("peak", "한 곳에 가장 몰아서 보는 헤드")]:
    M = S["학습 후"][k].clone()
    for l, hh, _ in picks:
        M[l, hh] = -1                                  # 이미 고른 헤드는 빼고 고른다
    i = int(M.argmax())
    picks.append((i // H, i % H, lab))
    say(f"{lab}: 블록 {i // H + 1} 헤드 {i % H + 1} | 학습 전 {S['학습 전'][k].view(-1)[i]:.2f} → 학습 후 {S['학습 후'][k].view(-1)[i]:.2f}")

sent = "시간 아깝다 최악\n이 영화 정말 재밌다 배우 연기도 좋고 음악도 좋았다"
ids = tok.encode(sent)
labels = [tok.decode([i]).replace("\n", "(줄바꿈)") for i in ids]
A0, A1 = attention(init, ids), attention(trained, ids)
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for c, (l, hh, lab) in enumerate(picks):
    for r, (A, when) in enumerate([(A0, "학습 전"), (A1, "학습 후")]):
        ax = axes[r, c]
        ax.imshow(A[l, hh].numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(ids))); ax.set_xticklabels(labels, rotation=90, fontsize=9)
        ax.set_yticks(range(len(ids))); ax.set_yticklabels(labels, fontsize=9)
        ax.set_title(f"{when} · 블록 {l + 1} 헤드 {hh + 1}\n({lab})", fontsize=11)
        if c == 0:
            ax.set_ylabel("보는 token (쿼리)")
        if r == 1:
            ax.set_xlabel("보는 대상 (키)")
fig.suptitle("리뷰 두 개: \"" + sent.replace("\n", " / ") + "\" — 진할수록 많이 본다 (한 줄의 합 = 1)", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "attention_heads_examples.png"), dpi=120); plt.close(fig)
say("-> attention_heads_examples.png")
open(TXT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
