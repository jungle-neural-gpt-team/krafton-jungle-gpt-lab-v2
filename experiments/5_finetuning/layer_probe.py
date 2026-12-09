# 층마다 감성이 얼마나 드러나는지 재기 (선형 탐침, linear probe)
#   모델은 얼린 채로, 층마다 "마지막 실제 token의 벡터"(288개 숫자)를 꺼내고,
#   그 벡터만 보고 긍정/부정을 맞히는 가장 단순한 분류기(로지스틱 회귀)를 따로 학습한다.
#   정확도가 높을수록 그 층의 벡터에 감성이 "한 방향으로" 잘 드러나 있다는 뜻이다.
#   비교하는 모델 (모두 같은 구조, emb 288, 블록 4개):
#     무작위    : 파운데이션 모델과 같은 구조, 학습 전 무작위 가중치
#     사전 학습  : 파운데이션 모델 (미세 튜닝 전)
#     마지막 블록 : 마지막 블록 + norm + head만 미세 튜닝 (lr 1e-3, 이 범위에서 검증 정확도가 가장 좋았던 학습률)
#     전체      : 전체 미세 튜닝 (lr 5e-5, 이 범위에서 검증 정확도가 가장 좋았던 학습률)
#   데이터: 감성 train 1만 개로 분류기 학습, val 2천 개로 규제 세기 고르기, test 1만 개로 보고
#   python experiments/5_finetuning/layer_probe.py  → plots/layer_probe.png, results/layer_probe.txt
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import torch
import torch.nn.functional as F
from finetune_common import RES, get_sentiment_tokens, make_loaders
from run import BASE, build, load_backbone
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

torch.set_num_threads(int(os.environ.get("THREADS", 6)))
LAYERS = ["임베딩", "블록 1", "블록 2", "블록 3", "블록 4", "final_norm"]


def load_models():
    models = {}
    c = dict(BASE)
    models["무작위 (학습 전)"] = load_backbone({**c, "init": "random"}, 1)
    models["사전 학습 (미세 튜닝 전)"] = load_backbone(c, 1)
    for label, fname in [("마지막 블록 미세 튜닝", "clf_probe_last_lr1e-3_s1.pt"), ("전체 미세 튜닝", "clf_full_s1.pt")]:
        saved = torch.load(os.path.join(RES, fname), map_location="cpu")
        m = build({**c, **{k: v for k, v in saved["cfg"].items() if k in c and k != "found"}}, 1)
        m.load_state_dict(saved["model_state_dict"])
        models[label] = m
    return models


@torch.no_grad()
def features(model, loader):
    """층마다 마지막 실제 token의 벡터를 모은다 → 층 수 x (N, 288)"""
    model.eval()
    outs = [[] for _ in LAYERS]
    ys = []
    for x, y in loader:
        B, T = x.shape
        last = ((x != 0) * torch.arange(T)).max(dim=1).values
        rows = torch.arange(B)
        h = model.tok_emb(x) + model.pos_emb(torch.arange(T))
        outs[0].append(h[rows, last])
        for i, blk in enumerate(model.trf_blocks):
            h = blk(h)
            outs[i + 1].append(h[rows, last])
        outs[-1].append(model.final_norm(h)[rows, last])
        ys.append(y)
    return [torch.cat(o) for o in outs], torch.cat(ys)


def probe(Xtr, ytr, Xva, yva, Xte, yte):
    """표준화 + 로지스틱 회귀. 규제 세기(weight decay)는 val 정확도로 고른다."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    best = None
    for wd in [1e-4, 1e-3, 1e-2, 1e-1]:
        torch.manual_seed(0)
        lin = torch.nn.Linear(Xtr.shape[1], 2)
        opt = torch.optim.LBFGS(lin.parameters(), max_iter=300, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(lin(Xtr), ytr) + wd * lin.weight.pow(2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            acc = lambda X, y: (lin(X).argmax(-1) == y).float().mean().item()
            r = dict(wd=wd, train=acc(Xtr, ytr), val=acc(Xva, yva), test=acc(Xte, yte))
        if best is None or r["val"] > best["val"]:
            best = r
    return best


def main():
    d = get_sentiment_tokens()
    tr, va, te = make_loaders(d, BASE["n_train"], BASE["n_val"], BASE["n_test"], batch=64, seed=1)
    tr = torch.utils.data.DataLoader(tr.dataset, batch_size=64, shuffle=False, collate_fn=tr.collate_fn)
    results = {}
    for label, model in load_models().items():
        (Ftr, ytr), (Fva, yva), (Fte, yte) = features(model, tr), features(model, va), features(model, te)
        results[label] = [probe(Ftr[i], ytr, Fva[i], yva, Fte[i], yte) for i in range(len(LAYERS))]
        print(label, " | ".join(f"{n} {r['test'] * 100:.1f}" for n, r in zip(LAYERS, results[label])), flush=True)

    lines = ["층마다 마지막 실제 token 벡터로 학습한 로지스틱 회귀의 정확도 (test %, 괄호: 그 분류기의 train %)"]
    for label, rs in results.items():
        lines.append(f"  {label:18s} " + " | ".join(f"{n} {r['test'] * 100:.1f} ({r['train'] * 100:.1f})" for n, r in zip(LAYERS, rs)))
    open(os.path.join(RES, "layer_probe.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump(results, open(os.path.join(RES, "layer_probe.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    colors = {"무작위 (학습 전)": "#9a9a9a", "사전 학습 (미세 튜닝 전)": "#2a78c8",
              "마지막 블록 미세 튜닝": "#e06a1b", "전체 미세 튜닝": "#2e9e5b"}
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for label, rs in results.items():
        ys = [r["test"] * 100 for r in rs]
        ax.plot(LAYERS, ys, marker="o", lw=2, color=colors[label], label=label)
        ax.annotate(f"{ys[-1]:.1f}", (len(LAYERS) - 1, ys[-1]), textcoords="offset points", xytext=(8, -3),
                    fontsize=9, color=colors[label])
    ax.axhline(50, color="gray", ls=":", lw=1)
    ax.set_ylabel("감성 분류 test 정확도 (%)")
    ax.set_title("층마다 감성이 얼마나 드러나는가 (모델은 얼리고 로지스틱 회귀만 학습)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "plots", "layer_probe.png"), dpi=120)


if __name__ == "__main__":
    main()
