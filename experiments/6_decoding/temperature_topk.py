# 생성 설정 실험: temperature와 top-k가 다음 token 분포와 생성 문장에 미치는 영향 (교재 5.3)
#   모델: 개선한 파운데이션 모델 best_A_drop0.4_epochs30.pt (학습 없음, 생성만)
#   생성 함수: 과제 제공 src/train.py의 generate() 그대로 사용
#   A) 다음 token 확률 분포: temperature와 top-k를 바꾸면 1등 확률, 엔트로피, 실제 후보 수가 어떻게 바뀌는가
#   B) 생성 문장: 같은 설정으로 여러 번 뽑았을 때 문장끼리 얼마나 다른가(다양성), 모델이 보기에 얼마나 자연스러운가(NLL)
#   python experiments/6_decoding/temperature_topk.py
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from finetune_common import FOUNDATION, VOCAB_PATH
from pretrain_common import build_model
from src.bpe import BPETokenizer
from src.train import generate

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "plots")
JSON = os.path.join(HERE, "results", "decoding.json")
os.makedirs(OUT, exist_ok=True)

PROMPTS = ["이 영화는", "배우들 연기가", "진짜 최악", "시간 가는 줄", "아이들이 좋아할"]
TEMPS = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
TOPKS = [None, 40, 5]
GEN_SETTINGS = [("greedy (항상 1등)", 0.0, None), ("T 0.7, top-k 40", 0.7, 40), ("T 1.0", 1.0, None),
                ("T 1.0, top-k 5", 1.0, 5), ("T 1.5", 1.5, None), ("T 1.5, top-k 40", 1.5, 40), ("T 2.0", 2.0, None)]
N_SAMPLES, N_NEW = 10, 30


def load():
    saved = torch.load(FOUNDATION, map_location="cpu")
    c = dict(saved["config"]); c["drop"] = 0.0
    m = build_model(c).cpu(); m.load_state_dict(saved["model_state_dict"]); m.eval()
    return m, c["T"]


def dist(logits, T, k):
    """generate()와 같은 순서로 top-k → temperature → softmax 한 확률 분포"""
    if k is not None:
        v, _ = torch.topk(logits, k)
        logits = torch.where(logits < v[-1], torch.tensor(float("-inf")), logits)
    return torch.softmax(logits / T, dim=-1)


def stats(p):
    nz = p[p > 0]
    H = -(nz * nz.log()).sum().item()
    return dict(top1=p.max().item(), entropy=H, eff=math.exp(H), nonzero=int((p > 0).sum()),
                top10_mass=p.topk(10).values.sum().item())


def nll(model, ids, n_prompt):
    """모델(T=1, top-k 없음)이 생성된 token들에 매긴 평균 -log 확률. 낮을수록 모델이 보기에 '그럴듯한' 문장"""
    with torch.no_grad():
        lp = torch.log_softmax(model(ids[:, :-1]), dim=-1)
    tgt = ids[:, 1:]
    tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[:, n_prompt - 1:]
    return -tok_lp.mean().item()


def distinct2(seqs):
    grams = [tuple(s[i:i + 2]) for s in seqs for i in range(len(s) - 1)]
    return len(set(grams)) / max(1, len(grams))


def main():
    torch.set_num_threads(2)
    model, ctx = load()
    tok = BPETokenizer().load(VOCAB_PATH)
    res = {"A": {}, "B": {}}

    # A) 다음 token 분포
    for p in PROMPTS:
        idx = torch.tensor([tok.encode(p)])
        with torch.no_grad():
            logits = model(idx)[0, -1]
        res["A"][p] = {f"T{T}_k{k}": stats(dist(logits, T, k)) for T in TEMPS for k in TOPKS}
    avg = {key: {m: sum(res["A"][p][key][m] for p in PROMPTS) / len(PROMPTS) for m in ("top1", "entropy", "eff", "top10_mass")}
           for key in res["A"][PROMPTS[0]]}
    res["A_avg"] = avg

    # 그림 1: "이 영화는" 다음 token 상위 15개 확률, temperature별
    idx = torch.tensor([tok.encode(PROMPTS[0])])
    with torch.no_grad():
        logits = model(idx)[0, -1]
    order = torch.topk(logits, 15).indices
    labels = [repr(tok.decode([i]))[1:-1] for i in order.tolist()]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, T in zip(axs, (0.5, 1.0, 2.0)):
        p = dist(logits, T, None)
        ax.bar(range(15), p[order].numpy(), color="tab:blue")
        s = stats(p)
        ax.set_title(f"T = {T}: 1등 {s['top1']:.2f}, 상위 10개 합 {s['top10_mass']:.2f}")
        ax.set_xticks(range(15)); ax.set_xticklabels(labels, rotation=60, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
    axs[0].set_ylabel("다음 token 확률")
    fig.suptitle("'이 영화는' 다음 token 확률 (상위 15개, 같은 logits를 temperature로 나눈 것만 다름)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "next_token_bars.png"), dpi=120); plt.close(fig)

    # B) 생성 문장
    for name, T, k in GEN_SETTINGS:
        seqs, nlls, texts = [], [], {}
        for pi, p in enumerate(PROMPTS):
            base = torch.tensor([tok.encode(p)])
            texts[p] = []
            for s in range(N_SAMPLES if T > 0 else 1):
                torch.manual_seed(1000 * pi + s)
                out = generate(model, base, N_NEW, ctx, temperature=T, top_k=k)
                new = out[0, base.shape[1]:].tolist()
                seqs.append(new)
                nlls.append(nll(model, out, base.shape[1]))
                texts[p].append(tok.decode(out[0].tolist()))
        per_prompt = [len(set(map(tuple, seqs[i * (N_SAMPLES if T > 0 else 1):(i + 1) * (N_SAMPLES if T > 0 else 1)])))
                      for i in range(len(PROMPTS))]
        res["B"][name] = dict(T=T, k=k, distinct2=distinct2(seqs), nll=sum(nlls) / len(nlls),
                              unique_per_prompt=sum(per_prompt) / len(per_prompt), texts=texts)
        print(f"{name:16s} | 다른 문장 {res['B'][name]['unique_per_prompt']:.1f}/{N_SAMPLES if T > 0 else 1} | "
              f"distinct-2 {res['B'][name]['distinct2']:.2f} | NLL {res['B'][name]['nll']:.2f} | {texts[PROMPTS[0]][0]!r}", flush=True)

    with open(JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def plot_from_json():
    """결과 json으로 그림 2·3·4를 그린다: temperature별 1등 확률, top-k별 실제 후보 수, 다양성 vs 그럴듯함"""
    def save(fig, name):
        fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=120); plt.close(fig)
    e = json.load(open(JSON, encoding="utf-8")); avg = e["A_avg"]
    TEMPS = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    for m, fname, ylab, title, logy in [("top1", "temperature_top1.png", "1등 token 확률 (프롬프트 5개 평균)", "temperature가 클수록 1등 token의 확률이 내려간다", False),
                                        ("eff", "topk_candidates.png", "실제 후보 수 = exp(엔트로피), 로그 눈금", "top-k는 실제 후보 수가 k를 넘지 못하게 막는다", True)]:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for k, col in [(None, "tab:blue"), (40, "tab:orange"), (5, "tab:green")]:
            ax.plot(TEMPS, [avg[f"T{T}_k{k}"][m] for T in TEMPS], "o-", color=col, label="top-k 없음" if k is None else f"top-k {k}")
        if logy: ax.set_yscale("log")
        ax.set_xlabel("temperature"); ax.set_ylabel(ylab); ax.set_title(title); ax.grid(alpha=0.3); ax.legend()
        save(fig, fname)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for name, r in e["B"].items():
        ax.scatter(r["nll"], r["distinct2"], s=60)
        ax.annotate(name, (r["nll"], r["distinct2"]), textcoords="offset points", xytext=(6, 4), fontsize=9)
    xs = [r["nll"] for r in e["B"].values()]
    ax.set_xlim(min(xs) - 0.4, max(xs) + 0.9); ax.set_ylim(0.5, 1.05)
    ax.set_xlabel("생성한 token의 평균 NLL (모델이 보기에 낮을수록 그럴듯함)")
    ax.set_ylabel("distinct-2 (서로 다른 2-token 조각 비율, 높을수록 다양)")
    ax.set_title("생성 설정별 다양성과 그럴듯함 (프롬프트 5개 × 10번 생성)"); ax.grid(alpha=0.3)
    save(fig, "diversity_vs_nll.png")


if __name__ == "__main__":
    if sys.argv[1:] != ["plot"]:     # python temperature_topk.py plot  → 생성은 건너뛰고 그림만 다시 그림
        main()
    plot_from_json()

