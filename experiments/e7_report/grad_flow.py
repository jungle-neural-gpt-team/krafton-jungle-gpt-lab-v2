import json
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


def param_norm(params) -> float:
    total = 0.0
    for p in params:
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return total ** 0.5


def main():
    e4.set_scale("light")
    data, _ = e4.load_data(1)
    train_dl = data[0]
    x, y = next(iter(train_dl))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    results = {}
    for n_layers in [1, 2, 4, 8, 12]:
        torch.manual_seed(0)
        if device.type == "mps":
            torch.mps.manual_seed(0)
        model = GPTModel({**LIGHT_CONFIG, "n_layers": n_layers}).to(device)
        model.train()
        loss = calc_loss_batch(x, y, model, device)
        loss.backward()

        row = {
            "n_layers": n_layers,
            "global_grad_norm": param_norm(model.parameters()),
            "tok_emb": param_norm(model.tok_emb.parameters()),
            "pos_emb": param_norm(model.pos_emb.parameters()),
            "final_norm": param_norm(model.final_norm.parameters()),
            "out_head": param_norm(model.out_head.parameters()),
            "blocks": {},
        }
        for i, block in enumerate(model.trf_blocks):
            row["blocks"][str(i)] = param_norm(block.parameters())
        results[f"L{n_layers}"] = row

    out = HERE / "e7_grad_flow.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    HERE = Path(__file__).resolve().parent
    main()
