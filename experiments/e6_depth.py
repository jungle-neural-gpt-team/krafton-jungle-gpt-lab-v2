"""Day 6 실험: 블록을 깊게 쌓을 때 숏컷과 LayerNorm이 없으면 무엇이 망가지는가?

학습 없이, 무작위 초기화 GPTModel(블록 12개)에 순전파 1번 + 역전파 1번.
  실험 1 (숏컷 빼기): 블록마다 W_query 기울기 크기
  실험 2 (LN 빼기):   블록마다 출력 값 크기(표준편차)
실행: python experiments/e6_depth.py   → experiments/e6_report/e6_depth.json, e6_depth.png
"""
import json, os, sys, types
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from configs import SMOKE_CONFIG
from model import GPTModel

N_LAYERS, SEEDS = 12, [0, 1, 2]


def block_forward(self, x, shortcut, ln, ffn=True, post=False):
    if post:  # Post-LN (원조 Transformer): 더한 뒤에 정규화 → 주 도로 위에 LN
        x = self.norm1(x + self.drop_shortcut(self.att(x)))
        return self.norm2(x + self.drop_shortcut(self.ff(x))) if ffn else x
    a = self.drop_shortcut(self.att(self.norm1(x) if ln else x))
    x = x + a if shortcut else a
    if not ffn:  # FFN(비선형) 빼기
        return x
    f = self.drop_shortcut(self.ff(self.norm2(x) if ln else x))
    return x + f if shortcut else f


def run(seed, shortcut=True, ln=True, ffn=True, post=False):
    cfg = dict(SMOKE_CONFIG, n_layers=N_LAYERS, drop_rate=0.0)
    torch.manual_seed(seed)
    model = GPTModel(cfg)
    stds = []
    for b in model.trf_blocks:
        b.forward = types.MethodType(
            lambda self, x, s=shortcut, l=ln, f=ffn, p=post: block_forward(self, x, s, l, f, p), b)
        b.register_forward_hook(lambda m, i, o: stds.append(o.std().item()))
    idx = torch.randint(0, cfg["vocab_size"], (4, cfg["context_length"]))
    x_in = idx[:, :-1]  # GPTModel.forward는 Day 7 과제라, 같은 순서를 여기서 직접 계산
    pos = torch.arange(x_in.shape[1])
    h = model.drop_emb(model.tok_emb(x_in) + model.pos_emb(pos))
    logits = model.out_head(model.final_norm(model.trf_blocks(h)))
    loss = F.cross_entropy(logits.flatten(0, 1), idx[:, 1:].flatten())
    loss.backward()
    grads = [b.att.W_query.weight.grad.abs().mean().item() for b in model.trf_blocks]
    return {"std": stds, "grad": grads, "loss": loss.item()}


def mean_over_seeds(runs, key):
    return [sum(r[key][i] for r in runs) / len(runs) for i in range(N_LAYERS)]


if __name__ == "__main__":
    variants = {"전체": {}, "숏컷 없음": {"shortcut": False}, "LN 없음": {"ln": False},
                "FFN 없음": {"ffn": False}, "Post-LN": {"post": True}}
    out = {}
    for name, kw in variants.items():
        runs = [run(s, **kw) for s in SEEDS]
        out[name] = {"std": mean_over_seeds(runs, "std"), "grad": mean_over_seeds(runs, "grad"),
                     "loss": sum(r["loss"] for r in runs) / len(runs)}
        g, s = out[name]["grad"], out[name]["std"]
        print(f"{name:6s} | 기울기 블록1 {g[0]:.2e}  블록12 {g[-1]:.2e}  최종 loss {out[name]['loss']:.3f}"
              f" | 값 크기 블록1 {s[0]:.2f} → 블록12 {s[-1]:.2f}")

    rep = os.path.join(ROOT, "experiments", "e6_report"); os.makedirs(rep, exist_ok=True)
    json.dump({"config": dict(SMOKE_CONFIG, n_layers=N_LAYERS), "seeds": SEEDS, "results": out},
              open(os.path.join(rep, "e6_depth.json"), "w"), ensure_ascii=False, indent=1)

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        have = {f.name for f in font_manager.fontManager.ttflist}
        for fam in ["AppleGothic", "NanumGothic", "Malgun Gothic"]:
            if fam in have:
                plt.rcParams["font.family"] = [fam, "DejaVu Sans"]  # 한글 + 기호 대체 글꼴
                break
        plt.rcParams["axes.unicode_minus"] = False
        xs = list(range(1, N_LAYERS + 1))
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for name, c in zip(out, ["#1f6f5c", "#c0392b", "#7f6000", "#5b5ea6", "#888888"]):
            ax[0].plot(xs, out[name]["grad"], "o-", color=c, lw=2, ms=4, label=name)
            ax[1].plot(xs, out[name]["std"], "o-", color=c, lw=2, ms=4, label=name)
        ax[0].set_yscale("log"); ax[0].set_title("실험 1. 숏컷이 없으면 앞 블록 기울기가 사라질까?", loc="left")
        ax[0].set_xlabel("블록 번호"); ax[0].set_ylabel("W_query 기울기 |평균| (로그)")
        ax[1].set_yscale("log"); ax[1].set_title("실험 2. LN이 없으면 값이 커질까?", loc="left")
        ax[1].set_xlabel("블록 번호"); ax[1].set_ylabel("블록 출력 표준편차 (로그)")
        for a in ax: a.legend(frameon=False); a.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(rep, "e6_depth.png"), dpi=150)
    except Exception as e:
        print("그림 생략:", e)
