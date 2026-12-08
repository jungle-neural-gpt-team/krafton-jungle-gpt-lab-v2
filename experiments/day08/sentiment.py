"""Run the notebook's Smoke and Light configurations and compare tuning scopes."""

from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from src.bpe import BPETokenizer
from src.configs import (
    LIGHT_CONFIG, LIGHT_DATA, LIGHT_TRAIN, SMOKE_CONFIG, SMOKE_DATA, assert_vocab_match,
)
from src.dataset import create_dataloader_v1
from src.finetune import (
    NSMCDataset, classify_review, last_token_logits, load_sentiment_jsonl,
    prepare_for_classification, train_classifier_simple,
)
from src.model import GPTModel, generate_text_simple
from src.train import (
    calc_loss_loader, load_checkpoint, plot_losses, save_checkpoint,
    text_to_token_ids, token_ids_to_text, train_model_simple,
)
from src.utils import count_parameters, set_seed


DEVICE = torch.device("cpu")
SEED = 42
OUTPUT = Path(__file__).parent
PROMPT = "이 영화는"
REVIEWS = (
    ("배우들의 연기가 좋아서 끝까지 재밌게 봤어요.", "긍정"),
    ("전개가 지루하고 결말도 실망스러웠어요.", "부정"),
)


def plot_pretraining_history(train, val, seen, tokens_per_epoch):
    figure = plot_losses(torch.tensor(seen) / tokens_per_epoch, seen, train, val)
    figure.set_size_inches(8, 4)
    figure.tight_layout()
    figure.savefig(OUTPUT / "light_pretraining.png", dpi=120)
    plt.close(figure)


def pretrain_light(tokenizer, corpus, val_corpus):
    settings = LIGHT_TRAIN
    context = LIGHT_CONFIG["context_length"]
    train_loader = create_dataloader_v1(
        corpus[:LIGHT_DATA["chars"]], tokenizer, batch_size=settings["batch_size"],
        max_length=context, stride=context,
    )
    val_loader = create_dataloader_v1(
        val_corpus[:LIGHT_DATA["chars"] // 10], tokenizer, batch_size=settings["batch_size"],
        max_length=context, stride=context, shuffle=False, drop_last=False,
    )
    train_eval = DataLoader(train_loader.dataset, batch_size=settings["batch_size"])
    set_seed(SEED)
    model = GPTModel(LIGHT_CONFIG).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    with torch.no_grad():
        initial = [calc_loss_loader(loader, model, DEVICE) for loader in (train_eval, val_loader)]
    started = perf_counter()
    train, val, seen = train_model_simple(
        model, train_loader, val_loader, optimizer, DEVICE, num_epochs=settings["num_epochs"],
        eval_freq=settings["eval_freq"], eval_iter=settings["eval_iter"],
        start_context=PROMPT, tokenizer=tokenizer, grad_clip=settings["grad_clip"],
    )
    seconds = perf_counter() - started
    checkpoint = Path("data/day08_light_ckpt.pth")
    save_checkpoint(model, optimizer, checkpoint)
    model.eval()
    with torch.no_grad():
        final = [calc_loss_loader(loader, model, DEVICE) for loader in (train_eval, val_loader)]
    prompt = text_to_token_ids(PROMPT, tokenizer)
    sample = generate_text_simple(model, prompt, max_new_tokens=40, context_size=context)
    tokens_per_epoch = len(train_loader) * settings["batch_size"] * context
    plot_pretraining_history(train, val, seen, tokens_per_epoch)
    return checkpoint, {
        "params": count_parameters(model), "epochs": settings["num_epochs"],
        "updates": len(train_loader) * settings["num_epochs"], "seconds": seconds,
        "initial": initial, "final": final, "generation": token_ids_to_text(sample, tokenizer),
        "history": {"train_loss": train, "val_loss": val, "tokens_seen": seen},
    }


@torch.no_grad()
def score(model, loader, pad):
    model.eval()
    total_loss = 0.0
    correct = 0
    for tokens, labels in loader:
        logits = last_token_logits(model, tokens, pad)
        total_loss += cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=-1) == labels).sum().item()
    count = len(loader.dataset)
    return {"loss": total_loss / count, "accuracy": correct / count, "correct": correct}


def train_classifier(initial_model, train_set, val_set, tokenizer, epochs, tune_all=False):
    model = deepcopy(initial_model)
    if tune_all:
        model.requires_grad_(True)
    pad = tokenizer.get_pad_id()
    train_loader = DataLoader(train_set, batch_size=16, shuffle=True, drop_last=True,
                              generator=torch.Generator().manual_seed(SEED))
    train_eval = DataLoader(train_set, batch_size=64)
    val_loader = DataLoader(val_set, batch_size=64)
    initial = score(model, val_loader, pad)
    trained_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trained_params, lr=5e-4, weight_decay=0.1)
    set_seed(SEED)
    started = perf_counter()
    train_losses, val_losses, train_acc, val_acc, examples = train_classifier_simple(
        model, train_loader, val_loader, optimizer, DEVICE, num_epochs=epochs,
        eval_freq=50, eval_iter=5, pad_token_id=pad,
    )
    seconds = perf_counter() - started
    return model, {
        "trainable": sum(parameter.numel() for parameter in trained_params),
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "epochs": epochs, "train_reviews": len(train_set), "val_reviews": len(val_set),
        "updates": len(train_loader) * epochs, "seconds": seconds,
        "initial_validation": initial, "train": score(model, train_eval, pad),
        "validation": score(model, val_loader, pad),
        "history": {"train_loss": train_losses, "val_loss": val_losses, "train_accuracy": train_acc,
                    "val_accuracy": val_acc, "examples_seen": examples},
        "examples": [
            {"text": text, "expected": expected,
             "predicted": classify_review(text, model, tokenizer, DEVICE, train_set.max_length, pad)}
            for text, expected in REVIEWS
        ],
    }


def load_review_sets(tokenizer, context, n_train, n_val):
    pad = tokenizer.get_pad_id()
    return tuple(
        NSMCDataset(load_sentiment_jsonl(f"data/nsmc_sentiment_{split}.jsonl", limit=limit),
                    tokenizer, max_length=context, pad_token_id=pad)
        for split, limit in (("train", n_train), ("val", n_val))
    )


def run_scope_comparison(tokenizer, config, checkpoint, n_train, n_val, epochs, compare_all=False):
    assert_vocab_match(config, tokenizer)
    backbone = GPTModel(config)
    load_checkpoint(backbone, None, checkpoint, DEVICE)
    set_seed(SEED)
    initial_model = prepare_for_classification(backbone)
    context = config["context_length"]
    train_set, val_set = load_review_sets(tokenizer, context, n_train, n_val)
    print(f"Partial tuning | context={context} | train={len(train_set)} | val={len(val_set)}")
    _, partial = train_classifier(initial_model, train_set, val_set, tokenizer, epochs)
    results = {"partial": partial,
               "majority_validation_accuracy": max(sum(row["label"] == label for row in val_set.rows)
                                                   for label in (0, 1)) / len(val_set)}
    if compare_all:
        print("Full tuning | same checkpoint, classification head and batch order")
        _, full = train_classifier(initial_model, train_set, val_set, tokenizer, epochs, tune_all=True)
        assert partial["initial_validation"] == full["initial_validation"]
        results["full"] = full
    return results


def main():
    torch.set_num_threads(1)
    corpus = Path("data/nsmc_lm_train.txt").read_text(encoding="utf-8")
    val_corpus = Path("data/nsmc_lm_val.txt").read_text(encoding="utf-8")
    smoke_tok = BPETokenizer(SMOKE_DATA["vocab_size"]).train(corpus[:SMOKE_DATA["chars"]])
    smoke = run_scope_comparison(smoke_tok, SMOKE_CONFIG, Path("data/smoke_ckpt.pth"),
                                 n_train=2_000, n_val=500, epochs=2)
    light_tok = BPETokenizer(LIGHT_DATA["vocab_size"]).load(LIGHT_DATA["vocab_path"])
    light_path, pretraining = pretrain_light(light_tok, corpus, val_corpus)
    light = run_scope_comparison(light_tok, LIGHT_CONFIG, light_path,
                                 n_train=4_000, n_val=800, epochs=3, compare_all=True)
    results = {"torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
               "smoke": smoke, "light_pretraining": pretraining, "light": light}
    (OUTPUT / "sentiment_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    for label, run in (("Smoke partial", smoke["partial"]), ("Light partial", light["partial"]),
                       ("Light full", light["full"])):
        validation = run["validation"]
        print(f"{label}: val loss={validation['loss']:.4f}, accuracy={validation['accuracy']:.2%}, "
              f"trainable={run['trainable']:,}, time={run['seconds']:.2f}s")


if __name__ == "__main__":
    main()
