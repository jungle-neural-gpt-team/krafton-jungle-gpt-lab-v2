# 망가진 모델은 왜 val loss 6.29 근처에서 멈추나: 유니그램 플래토
#   유니그램 모델 = 앞 문장을 보지 않고, 학습 데이터에서 token이 나온 비율만으로 다음 token을 맞히는 모델
#   1) val loss 곡선: 정상 모델 vs 숏컷 없는 모델 vs 사후 층 정규화 블록 16개 모델(학습률 0.003), 유니그램 모델의 loss를 가로선으로
#   2) 모델이 준 다음 token 확률 vs 유니그램 확률 (점이 대각선 위에 있으면 유니그램 모델과 같은 답)
#   3) 숫자: 모델 예측과 유니그램 분포의 차이(KL), 앞 문장이 달라질 때 예측이 얼마나 바뀌는가
#   python experiments/3_transformer_block/unigram_plateau.py
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
import torch
import matplotlib.ticker
from small_gpt_variants import ROOT, CFG, get_loaders, ExpGPT, train, setup_plot, save
from src.bpe import BPETokenizer

torch.set_num_threads(int(os.environ.get("THREADS", "4")))
plt = setup_plot()
STEPS = 1200
OUT_TXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "unigram_plateau.txt")
lines = []


def say(s):
    print(s, flush=True); lines.append(s)


train_loader, val_loader = get_loaders()
V = CFG["vocab_size"]

# 1) 유니그램 모델: 학습 데이터의 정답 token 비율 (한 번도 안 나온 token도 확률 0이 되지 않게 1씩 더함)
counts = torch.ones(V)
for _, y in train_loader:
    counts += torch.bincount(y.flatten(), minlength=V)
p_uni = counts / counts.sum()
val_y = torch.cat([y.flatten() for _, y in val_loader])
uni_loss = -torch.log(p_uni[val_y]).mean().item()
say(f"아무것도 모르고 고르게 찍는 모델 val loss = ln({V}) = {math.log(V):.3f}")
say(f"유니그램 모델(token 비율만 아는 모델) val loss = {uni_loss:.3f}")

# 2) 세 모델 학습 (같은 seed, 같은 데이터, STEPS step). 사후 층 정규화는 층 정규화 실험에서 기울기가 사라진 학습률 0.003
MODELS = [("정상 모델 (과제 구조, 블록 2개)", dict(n_layers=2), 3e-4, "tab:blue"),
          ("숏컷 연결 없음 (블록 2개)", dict(n_layers=2, shortcut=False), 3e-4, "tab:red"),
          ("사후 층 정규화 (블록 16개, 학습률 0.003)", dict(n_layers=16, ln="post"), 3e-3, "tab:orange")]
hists, models = {}, {}
for name, kw, lr, _ in MODELS:
    torch.manual_seed(123)
    m = ExpGPT(CFG, **kw)
    hists[name] = train(m, train_loader, val_loader, STEPS, lr=lr, eval_every=25)
    models[name] = m.eval()
    say(f"[{name}] val loss {hists[name]['val'][0]:.3f} → {hists[name]['val'][-1]:.3f}")

# 그림 1: val loss 곡선과 유니그램 플래토
fig, ax = plt.subplots(figsize=(8, 5))
ax.axhspan(uni_loss - 0.04, uni_loss + 0.04, color="gold", alpha=0.35, label="유니그램 플래토 (token 비율만 아는 상태)")
ax.axhline(math.log(V), color="gray", ls=":", lw=1)
ax.text(STEPS, math.log(V) + 0.03, f"고르게 찍기 ln({V}) = {math.log(V):.2f}", ha="right", va="bottom", fontsize=9, color="gray")
ax.axhline(uni_loss, color="goldenrod", ls="--", lw=1)
ax.text(STEPS, uni_loss + 0.05, f"유니그램 모델 {uni_loss:.2f}", ha="right", va="bottom", fontsize=9, color="darkgoldenrod")
for name, _, _, col in MODELS:
    h = hists[name]
    ax.plot(h["val_step"], h["val"], color=col, lw=2, label=f"{name}: 마지막 {h['val'][-1]:.2f}")
ax.set_xlabel("학습 step"); ax.set_ylabel("val loss"); ax.set_ylim(None, math.log(V) + 0.25)
ax.set_title("망가진 모델은 유니그램 모델의 loss에서 멈춘다")
ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="lower left")
save(fig, "unigram_plateau_curves.png")

# 3) 앞 문장을 바꿔도 예측이 바뀌는가
tok = BPETokenizer().load(os.path.join(ROOT, "data", "nsmc_bpe_vocab_light.json"))
PROMPTS = ["이 영화 정말 재미", "배우들 연기가", "시간 아깝고 진짜"]



@torch.no_grad()
def next_probs(m, text):
    ids = torch.tensor([tok.encode(text)])
    return torch.softmax(m(ids)[0, -1], dim=-1)


fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharex=True, sharey=True)
PCOL = ["tab:green", "tab:purple", "tab:brown"]
for ax, (name, _, _, col) in zip(axes, MODELS):
    for text, pc in zip(PROMPTS, PCOL):
        p = next_probs(models[name], text)
        ax.scatter(p_uni.numpy(), p.numpy(), s=6, alpha=0.5, color=pc, label=f"앞 문장 \"{text}\"")
    ax.plot([1e-6, 1], [1e-6, 1], color="goldenrod", ls="--", lw=1.5, label="대각선 = 유니그램 모델과 같은 확률")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-5, 0.1); ax.set_ylim(1e-6, 1)
    for axis in (ax.xaxis, ax.yaxis):                          # 10⁻³ 대신 0.001처럼 보통 숫자로
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title(name, fontsize=11); ax.set_xlabel("유니그램 모델이 준 확률 (학습 데이터에서 token이 나온 비율)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("모델이 준 다음 token 확률")
axes[1].legend(fontsize=8, loc="upper left", markerscale=3)
fig.suptitle("점 하나 = 어휘 token 하나. 점이 대각선 위에 모이면, 앞 문장과 상관없이 token 비율대로 답하는 모델(유니그램)과 같다", fontsize=12)
save(fig, "unigram_plateau_next_token.png")


# 4) 숫자로: val 데이터 전체에서 예측 분포가 유니그램 분포와 얼마나 다른가 (KL, 0이면 똑같음)
@torch.no_grad()
def kl_to_unigram(m):
    tot, n = 0.0, 0
    for x, _ in val_loader:
        logp = torch.log_softmax(m(x), dim=-1)                 # (B, T, V)
        p = logp.exp()
        tot += (p * (logp - torch.log(p_uni))).sum(-1).sum().item()
        n += x.numel()
    return tot / n


say("\n[예측 분포와 유니그램 분포의 차이 KL (val 전체 평균, 0이면 유니그램과 똑같음)]")
for name, _, _, _ in MODELS:
    say(f"  {name:28s} {kl_to_unigram(models[name]):.3f}")
open(OUT_TXT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("saved", OUT_TXT)
