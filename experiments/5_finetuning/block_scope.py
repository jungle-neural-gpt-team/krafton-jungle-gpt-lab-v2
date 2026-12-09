# 어느 블록을 고칠 때 가장 도움이 되나: 블록 하나만(+ final_norm + head) 학습, 학습 파라미터 수는 모두 999,362개
#   블록마다 학습률 4개 중 검증 정확도가 가장 좋은 것을 고르고 test를 비교한다. 블록 4는 기존 hp_last_* 결과를 쓴다.
#   고른 모델마다 층별 선형 탐침(layer_probe.py와 같은 방법)도 잰다.
#   학습: python experiments/5_finetuning/run.py hp_blk{0,1,2}_lr{2e-4,5e-4,1e-3,2e-3} 1 scope=blk{0,1,2} lr=... save=1
#   그래프: python experiments/5_finetuning/block_scope.py → plots/block_scope.png, results/block_scope.txt
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import torch
from finetune_common import RES, get_sentiment_tokens, make_loaders
from run import BASE, build, load_backbone
from layer_probe import LAYERS, features, probe
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
torch.set_num_threads(int(os.environ.get("THREADS", 8)))


def load(name):
    return json.load(open(os.path.join(RES, f"{name}_s1.json"), encoding="utf-8"))


groups = {"블록 1만": [f"hp_blk0_lr{lr}" for lr in ("2e-4", "5e-4", "1e-3", "2e-3")],
          "블록 2만": [f"hp_blk1_lr{lr}" for lr in ("2e-4", "5e-4", "1e-3", "2e-3")],
          "블록 3만": [f"hp_blk2_lr{lr}" for lr in ("2e-4", "5e-4", "1e-3", "2e-3")],
          "블록 4만": ["hp_last_lr1e-5", "last"] + [f"hp_last_lr{lr}" for lr in ("2e-4", "5e-4", "1e-3", "2e-3", "5e-3")]}
lines = ["블록 하나만 + final_norm + head 학습 (학습 파라미터 999,362개), 학습률은 검증 정확도로 고름"]
chosen = {}
for g, names in groups.items():
    rs = [(n, load(n)) for n in names]
    n, r = max(rs, key=lambda t: max(t[1]["hist"]["val_acc"]))
    chosen[g] = (n, r)
    lines.append(f"  {g:6s} 학습률 {r['cfg']['lr']:g} | 검증 최고 {max(r['hist']['val_acc']) * 100:.1f}% | test {r['test_acc'] * 100:.1f}% "
                 f"| 학습률별 test: " + ", ".join(f"{d['cfg']['lr']:g} {d['test_acc'] * 100:.1f}" for _, d in rs))
full = json.load(open(os.path.join(RES, "full_s1.json"), encoding="utf-8"))
lines.append(f"  전체     학습률 5e-05 | 검증 최고 {max(full['hist']['val_acc']) * 100:.1f}% | test {full['test_acc'] * 100:.1f}% (학습 파라미터 4,894,850개)")

# 층별 선형 탐침: 사전 학습 모델 + 블록마다 고른 모델
d = get_sentiment_tokens()
tr, va, te = make_loaders(d, BASE["n_train"], BASE["n_val"], BASE["n_test"], batch=64, seed=1)
tr = torch.utils.data.DataLoader(tr.dataset, batch_size=64, shuffle=False, collate_fn=tr.collate_fn)
models = {"사전 학습 (미세 튜닝 전)": load_backbone(dict(BASE), 1)}
for g, (n, r) in chosen.items():
    fname = f"clf_{n}_s1.pt" if g != "블록 4만" else "clf_probe_last_lr1e-3_s1.pt"   # 블록 4 lr 1e-3은 layer_probe.py 때 같은 seed로 다시 학습해 저장
    saved = torch.load(os.path.join(RES, fname), map_location="cpu")
    m = build({**BASE, **{k: v for k, v in saved["cfg"].items() if k in BASE and k != "found"}}, 1)
    m.load_state_dict(saved["model_state_dict"])
    models[g] = m
probes = {}
for g, m in models.items():
    (Ftr, ytr), (Fva, yva), (Fte, yte) = features(m, tr), features(m, va), features(m, te)
    probes[g] = [probe(Ftr[i], ytr, Fva[i], yva, Fte[i], yte)["test"] * 100 for i in range(len(LAYERS))]
    print(g, probes[g], flush=True)
prev = json.load(open(os.path.join(RES, "layer_probe.json"), encoding="utf-8"))
probes["전체"] = [r["test"] * 100 for r in prev["전체 미세 튜닝"]]
lines.append("층별 선형 탐침 test % (" + ", ".join(LAYERS) + ")")
for g, ys in probes.items():
    lines.append(f"  {g:18s} " + " | ".join(f"{y:.1f}" for y in ys))
open(os.path.join(RES, "block_scope.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))

colors = {"블록 1만": "#7b4fc9", "블록 2만": "#2a78c8", "블록 3만": "#18a3a3", "블록 4만": "#e06a1b",
          "전체": "#2e9e5b", "사전 학습 (미세 튜닝 전)": "#9a9a9a"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1, 1.5]})
labels = list(chosen) + ["전체"]
vals = [chosen[g][1]["test_acc"] * 100 for g in chosen] + [full["test_acc"] * 100]
bars = a1.bar(labels, vals, color=[colors[g] for g in labels])
for b, v in zip(bars, vals):
    a1.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center", fontsize=10)
a1.set_ylim(70, 81)
a1.set_ylabel("감성 분류 test 정확도 (%)")
a1.set_title("한 블록만 학습 (모두 파라미터 999,362개)\n학습률은 블록마다 검증으로 고름", fontsize=11)
a1.grid(axis="y", alpha=0.3)
for g, ys in probes.items():
    a2.plot(LAYERS, ys, marker="o", lw=2, color=colors[g], label=g,
            ls="--" if g.startswith("사전") else "-")
a2.set_ylabel("층별 선형 탐침 test 정확도 (%)")
a2.set_title("층마다 감성이 얼마나 드러나는가", fontsize=11)
a2.grid(alpha=0.3)
a2.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "plots", "block_scope.png"), dpi=120)
