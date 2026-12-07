"""Day 7 검증과 NSMC 사전 학습 실험을 CPU에서 실행한다."""

import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

from src.bpe import BPETokenizer
from src.configs import (
    LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN,
    SMOKE_CONFIG, SMOKE_DATA, SMOKE_TRAIN,
    assert_vocab_match,
)
from src.dataset import create_dataloader_v1
from src.model import GPTModel
from src.train import (
    calc_loss_batch, calc_loss_loader, load_checkpoint, save_checkpoint, train_model_simple,
)
from src.utils import count_parameters, set_seed


DEVICE = torch.device("cpu")
PROMPT = "이 영화는"


def check_loss():
    set_seed(42)
    model = GPTModel(SMOKE_CONFIG).eval()
    vocab_size = SMOKE_CONFIG["vocab_size"]
    tokens = torch.randint(vocab_size, (4, 17))
    with torch.no_grad():
        initial_loss = calc_loss_batch(tokens[:, :-1], tokens[:, 1:], model, DEVICE).item()
    baseline = math.log(vocab_size)
    print(f"Initial loss: {initial_loss:.4f} | uniform baseline: {baseline:.4f}")
    assert abs(initial_loss - baseline) < 0.5

    set_seed(0)
    model = GPTModel(SMOKE_CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    tokens = torch.randint(vocab_size, (2, 9))
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    first_loss = calc_loss_batch(inputs, targets, model, DEVICE).item()
    for _ in range(200):
        optimizer.zero_grad()
        loss = calc_loss_batch(inputs, targets, model, DEVICE)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final_loss = calc_loss_batch(inputs, targets, model, DEVICE).item()
    print(f"Tiny batch (200 updates): {first_loss:.4f} -> {final_loss:.4f}")
    assert final_loss < 0.3 * first_loss


def run_pretraining(name, config, settings, tokenizer, train_text, val_text, epochs):
    assert_vocab_match(config, tokenizer)
    context = config["context_length"]
    batch_size = settings["batch_size"]
    train_loader = create_dataloader_v1(
        train_text, tokenizer, batch_size=batch_size, max_length=context, stride=context,
    )
    val_loader = create_dataloader_v1(
        val_text, tokenizer, batch_size=batch_size, max_length=context, stride=context,
        shuffle=False, drop_last=False,
    )
    train_eval = DataLoader(train_loader.dataset, batch_size=batch_size)
    set_seed(42)
    model = GPTModel(config).eval()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"],
    )

    with torch.no_grad():
        before = [calc_loss_loader(loader, model, DEVICE) for loader in (train_eval, val_loader)]
    print(f"\n{name} {epochs} epoch(s) | parameters={count_parameters(model):,} | "
          f"samples train/val={len(train_eval.dataset)}/{len(val_loader.dataset)} | "
          f"updates/epoch={len(train_loader)}")
    started = time.perf_counter()
    history = train_model_simple(
        model, train_loader, val_loader, optimizer, DEVICE, num_epochs=epochs,
        eval_freq=settings["eval_freq"], eval_iter=settings["eval_iter"],
        start_context=PROMPT, tokenizer=tokenizer, grad_clip=settings["grad_clip"],
    )
    elapsed = time.perf_counter() - started
    model.eval()
    with torch.no_grad():
        after = [calc_loss_loader(loader, model, DEVICE) for loader in (train_eval, val_loader)]
    assert all(math.isfinite(loss) for loss in before + after)
    print(f"Full train: {before[0]:.4f} -> {after[0]:.4f} | "
          f"full val: {before[1]:.4f} -> {after[1]:.4f} | {elapsed:.2f}s")
    print(f"Tokens seen at evaluation: {history[2]}")

    if name == "Smoke" and epochs == SMOKE_TRAIN["num_epochs"]:
        sample, _ = next(iter(val_loader))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "smoke.pth"
            save_checkpoint(model, optimizer, path)
            restored = GPTModel(config).eval()
            restored_optimizer = torch.optim.AdamW(restored.parameters())
            load_checkpoint(restored, restored_optimizer, path, DEVICE)
            with torch.no_grad():
                torch.testing.assert_close(model(sample), restored(sample), rtol=0, atol=0)
            torch.testing.assert_close(optimizer.state_dict(), restored_optimizer.state_dict())
        print("Smoke checkpoint: restored logits and AdamW state match")


def main():
    torch.set_num_threads(1)
    print(f"PyTorch {torch.__version__} | CPU threads: {torch.get_num_threads()}")
    check_loss()

    corpus = Path("data/nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_corpus = Path("data/nsmc_lm_val.txt").read_text(encoding="utf-8")
    smoke_text = corpus[:SMOKE_DATA["chars"]]
    smoke_val = val_corpus[:SMOKE_DATA["chars"] // 5]
    smoke_tok = BPETokenizer(SMOKE_DATA["vocab_size"]).train(smoke_text)
    run_pretraining("Smoke", SMOKE_CONFIG, SMOKE_TRAIN, smoke_tok, smoke_text, smoke_val,
                    SMOKE_TRAIN["num_epochs"])
    run_pretraining("Smoke", SMOKE_CONFIG, SMOKE_TRAIN, smoke_tok, smoke_text, smoke_val, 3)

    light_tok = BPETokenizer(LIGHT_DATA["vocab_size"]).load(LIGHT_DATA["vocab_path"])
    run_pretraining("Light", LIGHT_CONFIG, LIGHT_TRAIN, light_tok,
                    corpus[:LIGHT_DATA["chars"]], val_corpus[:LIGHT_DATA["chars"] // 10], 1)


if __name__ == "__main__":
    main()
