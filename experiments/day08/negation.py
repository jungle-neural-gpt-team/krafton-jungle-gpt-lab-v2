"""Measure how the Light sentiment classifier responds to Korean negation pairs."""

import json
from pathlib import Path
from statistics import mean

import torch

from experiments.day08.sentiment import DEVICE, OUTPUT, SEED, load_review_sets, train_classifier
from src.bpe import BPETokenizer
from src.configs import LIGHT_CONFIG, LIGHT_DATA, assert_vocab_match
from src.finetune import last_token_logits, prepare_for_classification
from src.model import GPTModel
from src.train import load_checkpoint
from src.utils import set_seed


CHECKPOINT = Path("data/day08_light_ckpt.pth")
# Freeze the examples and expected directions before running inference.
PAIRS = {
    "positive_base": (
        ("연기가 좋았다.", "연기가 좋지 않았다."),
        ("이 영화는 재미있었다.", "이 영화는 재미있지 않았다."),
        ("결말이 만족스러웠다.", "결말이 만족스럽지 않았다."),
        ("영화가 감동적이었다.", "영화가 감동적이지 않았다."),
        ("영상이 아름다웠다.", "영상이 아름답지 않았다."),
        ("등장인물이 매력적이었다.", "등장인물이 매력적이지 않았다."),
        ("연출이 훌륭했다.", "연출이 훌륭하지 않았다."),
        ("이 영화가 마음에 들었다.", "이 영화가 마음에 들지 않았다."),
        ("이 영화에 만족했다.", "이 영화에 만족하지 않았다."),
        ("이 영화는 볼 만했다.", "이 영화는 볼 만하지 않았다."),
    ),
    "negative_base": (
        ("연기가 나빴다.", "연기가 나쁘지 않았다."),
        ("이 영화는 지루했다.", "이 영화는 지루하지 않았다."),
        ("결말이 실망스러웠다.", "결말이 실망스럽지 않았다."),
        ("이 영화를 본 걸 후회했다.", "이 영화를 본 걸 후회하지 않았다."),
        ("연출이 산만했다.", "연출이 산만하지 않았다."),
        ("장면 전환이 어색했다.", "장면 전환이 어색하지 않았다."),
        ("결말이 뻔했다.", "결말이 뻔하지 않았다."),
        ("배경음악이 거슬렸다.", "배경음악이 거슬리지 않았다."),
        ("이야기가 혼란스러웠다.", "이야기가 혼란스럽지 않았다."),
        ("영화 보는 시간이 아까웠다.", "영화 보는 시간이 아깝지 않았다."),
    ),
}
EXPECTED_DIRECTION = {"positive_base": -1, "negative_base": 1}


@torch.no_grad()
def score_pairs(model, tokenizer, context):
    model.eval()
    pad = tokenizer.get_pad_id()
    results = {}
    for group, pairs in PAIRS.items():
        encoded = [tokenizer.encode(text) for pair in pairs for text in pair]
        longest = max(map(len, encoded))
        if longest > context:
            raise ValueError(f"{group}: a {longest}-token sentence exceeds context {context}")
        inputs = torch.tensor([ids + [pad] * (context - len(ids)) for ids in encoded], device=DEVICE)
        logits = last_token_logits(model, inputs, pad)
        probs = logits.softmax(dim=-1)[:, 1].reshape(-1, 2).tolist()
        classes = logits.argmax(dim=-1).reshape(-1, 2).tolist()
        direction = EXPECTED_DIRECTION[group]
        rows = [
            {"base": base, "negated": negated, "base_positive": before,
             "negated_positive": after, "delta": after - before,
             "expected_direction": direction, "matches_direction": (after - before) * direction > 1e-6,
             "base_label": labels[0], "negated_label": labels[1]}
            for (base, negated), (before, after), labels in zip(pairs, probs, classes)
        ]
        results[group] = {
            "pairs": rows, "longest_tokens": longest,
            "matches_direction": sum(row["matches_direction"] for row in rows),
            "mean_delta": mean(row["delta"] for row in rows),
            "label_changes": sum(row["base_label"] != row["negated_label"] for row in rows),
            "unchanged_score": sum(abs(row["delta"]) <= 1e-6 for row in rows),
        }
    return results


def main():
    torch.set_num_threads(1)
    tokenizer = BPETokenizer(LIGHT_DATA["vocab_size"]).load(LIGHT_DATA["vocab_path"])
    assert_vocab_match(LIGHT_CONFIG, tokenizer)
    context = LIGHT_CONFIG["context_length"]
    backbone = GPTModel(LIGHT_CONFIG)
    load_checkpoint(backbone, None, CHECKPOINT, DEVICE)
    set_seed(SEED)
    initial_classifier = prepare_for_classification(backbone)
    train_set, val_set = load_review_sets(tokenizer, context, n_train=4_000, n_val=800)
    model, metrics = train_classifier(initial_classifier, train_set, val_set, tokenizer,
                                      epochs=3, tune_all=True)
    results = score_pairs(model, tokenizer, context)
    path = OUTPUT / "negation_results.json"
    path.write_text(json.dumps({"seed": SEED, "context": context,
                               "classifier_validation": metrics["validation"], "groups": results},
                              ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Full validation: {metrics['validation']}")
    for group, result in results.items():
        print(f"{group}: {result['matches_direction']}/{len(result['pairs'])}, "
              f"mean delta={result['mean_delta']:+.4f}, label changes={result['label_changes']}, "
              f"longest sentence={result['longest_tokens']} tokens")
        for row in result["pairs"]:
            print(f"{row['base']} -> {row['negated']} | {row['base_positive']:.3f} -> "
                  f"{row['negated_positive']:.3f} ({row['delta']:+.3f})")


if __name__ == "__main__":
    main()
