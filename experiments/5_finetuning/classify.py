# 미세 튜닝한 감성 분류 모델로 리뷰를 직접 분류해 본다 (과제 제공 classify_review와 같은 순서 + 확률 표시)
#   python experiments/5_finetuning/classify.py last_s1 "이 영화 진짜 재밌다" "시간 아까움"
#   python experiments/5_finetuning/classify.py last_s1          # 문장을 계속 입력 (빈 줄이면 끝)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from finetune_common import RES, VOCAB_PATH
from run import build
from src.bpe import BPETokenizer
from src.finetune import last_token_logits

LABEL = {0: "부정", 1: "긍정"}


def load(name):
    saved = torch.load(os.path.join(RES, f"clf_{name}.pt"), map_location="cpu")
    model = build(saved["cfg"], 1)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    return model


def classify(model, tok, text):
    ids = tok.encode(text)[:model.pos_emb.weight.shape[0]]     # context_length보다 길면 자른다
    with torch.no_grad():
        logits = last_token_logits(model, torch.tensor([ids or [0]]), 0)[0]
    p = torch.softmax(logits, dim=-1)
    k = int(p.argmax())
    return LABEL[k], p[k].item()


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, tok = load(sys.argv[1]), BPETokenizer().load(VOCAB_PATH)
    texts = sys.argv[2:]
    if texts:
        for t in texts:
            lab, p = classify(model, tok, t)
            print(f"[{lab} {p * 100:5.1f}%] {t}")
    else:
        while True:
            t = input("리뷰> ").strip()
            if not t:
                break
            lab, p = classify(model, tok, t)
            print(f"  → {lab} (확신 {p * 100:.1f}%)")
