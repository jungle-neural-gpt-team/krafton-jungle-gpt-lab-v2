"""노트북에서 저장한 Smoke 체크포인트의 검증 loss와 출력을 비교한다."""

import argparse
import codecs
from pathlib import Path

import torch

from src.bpe import BYTE_OFFSET, BPETokenizer
from src.configs import SMOKE_CONFIG, SMOKE_DATA, SMOKE_TRAIN, assert_vocab_match
from src.dataset import create_dataloader_v1
from src.model import GPTModel, generate_text_simple
from src.train import calc_loss_batch, load_checkpoint, text_to_token_ids


PROMPTS = (
    "이 영화는",
    "이 영화는 정말",
    "이 영화를 보고",
    "영화 보는 내내",
    "주인공의 연기가",
    "배우들의 연기가",
    "스토리가 조금",
    "마지막 장면이",
    "기대하고 봤는데",
    "다시 보고 싶은",
)
DEFAULT_CHECKPOINTS = (Path("data/smoke_ckpt.pth"), Path("data/smoke_ckpt_3ep.pth"))
NEW_TOKENS = 50


def validation_loss(model, loader):
    loss_sum = 0.0
    token_count = 0
    for inputs, targets in loader:
        batch_tokens = targets.numel()
        loss_sum += calc_loss_batch(inputs, targets, model, "cpu").item() * batch_tokens
        token_count += batch_tokens
    return loss_sum / token_count


def count_generated_characters(model, tokenizer, prompt, context):
    inputs = text_to_token_ids(prompt, tokenizer)
    output = generate_text_simple(model, inputs, max_new_tokens=NEW_TOKENS, context_size=context)
    generated_ids = output[0, inputs.size(1):].tolist()
    raw = b"".join(tokenizer.id_to_token[token_id] for token_id in generated_ids
                   if token_id >= BYTE_OFFSET)

    # final=False는 생성 길이 제한으로 끝에서 잘린 글자의 바이트를 보류한다.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    text = decoder.decode(raw, final=False)
    return text.count("\ufffd"), sum("가" <= char <= "힣" for char in text)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="*", type=Path, default=DEFAULT_CHECKPOINTS)
    args = parser.parse_args()

    torch.set_num_threads(1)
    chars = SMOKE_DATA["chars"]
    train_text = Path("data/nsmc_lm_train.txt").read_text(encoding="utf-8")[:chars]
    val_text = Path("data/nsmc_lm_val.txt").read_text(encoding="utf-8")[:chars // 5]
    tokenizer = BPETokenizer(SMOKE_DATA["vocab_size"]).train(train_text)
    assert_vocab_match(SMOKE_CONFIG, tokenizer)
    context = SMOKE_CONFIG["context_length"]
    batch_size = SMOKE_TRAIN["batch_size"]
    train_loader = create_dataloader_v1(
        train_text, tokenizer, batch_size=batch_size, max_length=context, stride=context,
    )
    loader = create_dataloader_v1(
        val_text, tokenizer, batch_size=batch_size,
        max_length=context, stride=context, shuffle=False, drop_last=False,
    )

    model = GPTModel(SMOKE_CONFIG).eval()
    results = []
    epoch_labels = []
    print(f"Validation windows: {len(loader.dataset)} | generated tokens per prompt: {NEW_TOKENS}")
    for path in args.checkpoints:
        optimizer = torch.optim.AdamW(model.parameters())
        load_checkpoint(model, optimizer, path, "cpu")
        update_counts = {int(state["step"].item()) for state in optimizer.state.values()}
        if len(update_counts) != 1:
            raise ValueError(f"{path}: inconsistent or missing AdamW update counts: {update_counts}")
        updates, = update_counts
        epochs = f"{updates / len(train_loader):g}"
        counts = [count_generated_characters(model, tokenizer, prompt, context) for prompt in PROMPTS]
        results.append(counts)
        epoch_labels.append(epochs)
        replacements, hangul = zip(*counts)
        print(f"{path} | {epochs} epoch(s), {updates} updates: val={validation_loss(model, loader):.4f}, "
              f"replacements={sum(replacements)}, Hangul syllables={sum(hangul)}, "
              f"prompts with replacements={sum(count > 0 for count in replacements)}/{len(PROMPTS)}")

    order = " -> ".join(epoch_labels)
    print(f"Prompt | replacements ({order}) | Hangul syllables ({order})")
    for prompt, *counts in zip(PROMPTS, *results):
        replacements = " -> ".join(str(replacement) for replacement, _ in counts)
        hangul = " -> ".join(str(syllables) for _, syllables in counts)
        print(f"{prompt} | {replacements} | {hangul}")


if __name__ == "__main__":
    main()
