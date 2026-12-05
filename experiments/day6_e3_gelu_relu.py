# Day 6 실험 3 · GELU vs ReLU (FeedForward 가운데 활성화 함수만 교체)
# Light 설정 그대로 (블록 2개), 800 step (= Light 5 epoch), seed 2개
# 측정: (a) 죽은 칸 비율: FF 가운데 512칸 중, 검증 배치 10개(약 5,000 토큰) 전체에서 한 번도 양수가 안 된 칸
#           ReLU에서는 이런 칸의 출력과 기울기가 항상 0이라 다시 살아날 수 없다.
#           GELU에서는 같은 칸도 음수 쪽 기울기가 남아 있다.
#       (b) 거의 꺼진 칸 비율: 양수가 된 토큰 비율이 1% 미만인 칸
#       (c) train/val loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from day6_common import *

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

STEPS, SEEDS, EVERY = 800, [123, 456], 100
COLORS = {"gelu": "tab:blue", "relu": "tab:red"}
train_loader, val_loader = get_loaders()
val_batches = [x for i, (x, _) in enumerate(val_loader) if i < 10]


@torch.no_grad()
def unit_stats(model):
    """블록마다 (죽은 칸 비율, 거의 꺼진 칸 비율). 활성화 함수에 들어가기 직전 값(Linear 1 출력)을 본다."""
    model.eval()
    pre = {i: [] for i in range(len(model.blocks))}
    hooks = [blk.ff.layers[0].register_forward_hook(lambda mod, inp, out, i=i: pre[i].append(out.flatten(0, 1)))
             for i, blk in enumerate(model.blocks)]
    for x in val_batches:
        model(x)
    for hk in hooks:
        hk.remove()
    model.train()
    out = []
    for i in pre:
        a = torch.cat(pre[i])                       # (토큰 수, 512)
        pos_rate = (a > 0).float().mean(0)          # 칸마다 양수가 된 토큰 비율
        out.append(((pos_rate == 0).float().mean().item(), (pos_rate < 0.01).float().mean().item()))
    model.train()
    return out


res = {}
for act in ["gelu", "relu"]:
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = ExpGPT(CFG, CFG["n_layers"], act=act)
        track = {"step": [0], "stats": [unit_stats(m)]}

        def on_step(model, step):
            if (step + 1) % EVERY == 0:
                track["step"].append(step + 1)
                track["stats"].append(unit_stats(model))

        h = train(m, train_loader, val_loader, STEPS, on_step=on_step)
        res[(act, seed)] = (h, track)
        last = track["stats"][-1]
        print(f"[{act} seed {seed}] val loss {h['val'][0]:.3f} → {h['val'][-1]:.3f} (최저 {min(h['val']):.3f}) | "
              + " | ".join(f"블록{i + 1} 죽은 칸 {d * 100:.1f}% 거의 꺼짐 {n * 100:.1f}%" for i, (d, n) in enumerate(last)),
              flush=True)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
for act in ["gelu", "relu"]:
    for k, seed in enumerate(SEEDS):
        h, tr = res[(act, seed)]
        ls = "-" if k == 0 else ":"
        dead = [sum(d for d, _ in s) / len(s) * 100 for s in tr["stats"]]
        near = [sum(n for _, n in s) / len(s) * 100 for s in tr["stats"]]
        axes[0].plot(tr["step"], dead, "o" + ls, color=COLORS[act], label=f"{act} seed {seed}")
        axes[1].plot(tr["step"], near, "o" + ls, color=COLORS[act], label=f"{act} seed {seed}")
        axes[2].plot(h["val_step"], h["val"], "o" + ls, color=COLORS[act], label=f"{act} seed {seed} val")
axes[0].set_title("(a) 죽은 칸 비율 (한 번도 양수 아님, 블록 평균)")
axes[1].set_title("(b) 거의 꺼진 칸 비율 (양수 토큰 1% 미만)")
axes[2].set_title("(c) val loss")
for ax, yl in zip(axes, ["%", "%", "loss"]):
    ax.set_xlabel("step"); ax.set_ylabel(yl); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("day6_e3_gelu_relu.png", dpi=120)
print("saved")
