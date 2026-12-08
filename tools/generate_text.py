"""Try text continuation with the pretrained Light GPT in a terminal."""

import argparse
from pathlib import Path

import torch

from src.bpe import BPETokenizer
from src.configs import LIGHT_CONFIG, LIGHT_DATA, assert_vocab_match
from src.model import GPTModel, generate_text_simple
from src.train import load_checkpoint, text_to_token_ids, token_ids_to_text


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "data/day08_light_ckpt.pth"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-new-tokens", type=int, default=40,
                        help="number of tokens to append to each prompt (default: 40)")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")
    if not CHECKPOINT.is_file():
        parser.exit(1, "Light 체크포인트가 필요합니다. 프로젝트 루트에서 "
                    "`python -m experiments.day08.sentiment`를 실행하면 생성됩니다.\n")

    torch.set_num_threads(1)
    device = torch.device("cpu")
    tokenizer = BPETokenizer(LIGHT_DATA["vocab_size"]).load(ROOT / LIGHT_DATA["vocab_path"])
    assert_vocab_match(LIGHT_CONFIG, tokenizer)
    model = GPTModel(LIGHT_CONFIG).eval()
    load_checkpoint(model, None, CHECKPOINT, device)
    context = LIGHT_CONFIG["context_length"]

    print(f"Light GPT | 문맥 {context}토큰 | greedy 이어 쓰기 {args.max_new_tokens}토큰 | 종료 /quit")
    while True:
        try:
            text = input("입력> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.strip() == "/quit":
            break
        if not text.strip():
            continue

        prompt = text_to_token_ids(text, tokenizer).to(device)
        output = generate_text_simple(model, prompt, args.max_new_tokens, context)
        continuation = token_ids_to_text(output[:, prompt.size(1):], tokenizer)
        print(f"이어 쓰기> {continuation}")


if __name__ == "__main__":
    main()
