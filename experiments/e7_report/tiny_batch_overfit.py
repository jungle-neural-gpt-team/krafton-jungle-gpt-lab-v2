import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import e4_2_heads as e4  # noqa: E402
from configs import LIGHT_CONFIG, LIGHT_TRAIN  # noqa: E402
from model import GPTModel  # noqa: E402
from train import calc_loss_batch  # noqa: E402


def main():
    e4.set_scale("light")
    data, _ = e4.load_data(1)
    train_dl = data[0]
    x, y = next(iter(train_dl))
    x, y = x[:2], y[:2]  # (2, 7) tiny batch

    torch.manual_seed(0)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(0)

    model = GPTModel({**LIGHT_CONFIG, "n_layers": 2})
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=LIGHT_TRAIN["learning_rate"],
        weight_decay=0.1,
    )
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    x, y = x.to(device), y.to(device)

    first = calc_loss_batch(x, y, model, device).item()
    print(f"start loss: {first:.4f}")
    for step in range(1, 201):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = calc_loss_batch(x, y, model, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 50 == 0:
            print(f"step {step:3d}: loss={loss.item():.4f}")
    print(f"final loss: {loss.item():.6f}")


if __name__ == "__main__":
    main()
