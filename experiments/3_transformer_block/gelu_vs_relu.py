# GELU는 ReLU의 어떤 문제를 해결했는가
# 피드 포워드 가운데 활성화 함수만 GELU / ReLU로 바꾼다. Light 설정(블록 2개), 800 step, seed 2개.
# 학습률 2가지: 0.0003(Light 기본) / 0.01(약 33배). 학습률이 크면 칸이 음수 쪽으로 크게 밀려 죽기 쉽다.
# 측정 (100 step마다):
#   (a) 죽은 칸 비율: 피드 포워드 가운데 512칸 중, 검증 배치 10개(5,120토큰) 전체에서 한 번도 양수가 안 된 칸
#   (b) 기울기가 정확히 0인 칸 비율: 학습 배치 하나로 역전파했을 때, 그 칸으로 들어가는 가중치 128개의 기울기가 모두 0인 칸
#   (c) val loss
import torch
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from small_gpt_variants import *
plt = setup_plot()

STEPS, SEEDS, EVERY, LRS = 800, [123, 456], 100, [3e-4, 1e-2]
COLORS = {"gelu": "tab:blue", "relu": "tab:red"}
NAME = {"gelu": "GELU", "relu": "ReLU"}
train_loader, val_loader = get_loaders()
val_batches = [x for i, (x, _) in enumerate(val_loader) if i < 10]
gx, gy = next(iter(val_loader))


@torch.no_grad()
def dead_rate(model):
    model.eval()
    pre = {i: [] for i in range(len(model.blocks))}
    hooks = [blk.ff.layers[0].register_forward_hook(lambda mod, inp, out, i=i: pre[i].append(out.flatten(0, 1)))
             for i, blk in enumerate(model.blocks)]
    for x in val_batches:
        model(x)
    for hk in hooks:
        hk.remove()
    model.train()
    return sum(((torch.cat(pre[i]) > 0).float().mean(0) == 0).float().mean().item() for i in pre) / len(pre)


def zero_grad_rate(model):
    model.eval()
    model.zero_grad()
    loss_fn(model, gx, gy).backward()
    rates = [(blk.ff.layers[0].weight.grad.abs().sum(1) == 0).float().mean().item() for blk in model.blocks]
    model.zero_grad()
    model.train()
    return sum(rates) / len(rates)


res = {}
for lr in LRS:
    for act in ["gelu", "relu"]:
        for seed in SEEDS:
            torch.manual_seed(seed)
            m = ExpGPT(CFG, CFG["n_layers"], act=act)
            tr = {"step": [0], "dead": [dead_rate(m)], "zero": [zero_grad_rate(m)]}

            def on_step(model, step):
                if (step + 1) % EVERY == 0:
                    tr["step"].append(step + 1)
                    tr["dead"].append(dead_rate(model))
                    tr["zero"].append(zero_grad_rate(model))

            h = train(m, train_loader, val_loader, STEPS, lr=lr, on_step=on_step)
            res[(lr, act, seed)] = (h, tr)
            print(f"[lr {lr:g} {NAME[act]} seed {seed}] 죽은 칸 " + " ".join(f"{d * 100:.1f}" for d in tr["dead"])
                  + " (%) | 기울기 0인 칸 " + " ".join(f"{z * 100:.1f}" for z in tr["zero"])
                  + f" (%) | val loss {h['val'][-1]:.3f} (최저 {min(h['val']):.3f})", flush=True)


def plot(key, title, ylabel, name):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for j, lr in enumerate(LRS):
        ax = axes[j]
        for act in ["gelu", "relu"]:
            for k, seed in enumerate(SEEDS):
                h, tr = res[(lr, act, seed)]
                ls = "-" if k == 0 else ":"
                if key == "val":
                    ax.plot(h["val_step"], h["val"], "o" + ls, color=COLORS[act], label=f"{NAME[act]} seed {seed}")
                else:
                    ax.plot(tr["step"], [v * 100 for v in tr[key]], "o" + ls, color=COLORS[act], label=f"{NAME[act]} seed {seed}")
        ax.set_title(f"{title}, 학습률 {lr:g}"); ax.set_xlabel("step"); ax.set_ylabel(ylabel); ax.legend(fontsize=8)
    save(fig, name)


plot("dead", "(a) 죽은 칸 비율", "%", "gelu_relu_a_dead.png")
plot("zero", "(b) 기울기가 정확히 0인 칸 비율", "%", "gelu_relu_b_zero_grad.png")
plot("val", "(c) val loss", "val loss", "gelu_relu_c_loss.png")
