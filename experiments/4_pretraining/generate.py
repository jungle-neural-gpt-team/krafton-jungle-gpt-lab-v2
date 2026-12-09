# 파운데이션 모델로 문장 이어 쓰기 (Basic 기준 모델 basic_base_final.pt)
#   python experiments/4_pretraining/generate.py                 # 예시 문장들
#   python experiments/4_pretraining/generate.py "아이들이 좋아할"  # 직접 넣은 문장
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("PRETRAIN_RES", os.path.join(HERE, "results", "basic"))
sys.path.insert(0, HERE)
import torch
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from pretrain_common import ROOT, RES, BASE, BASIC_BASE, build_model
from src.bpe import BPETokenizer
from src.model import generate_text_simple
from src.train import text_to_token_ids, token_ids_to_text

VOCAB_BASIC = os.environ.get("BASIC_VOCAB", os.path.join(ROOT, "data", "nsmc_bpe_vocab_basic.json"))
CKPT = os.environ.get("DAY7_CKPT", os.path.join(RES, "basic_base_final.pt"))
T = 128

model = build_model({**BASE, **BASIC_BASE}).cpu()
model.load_state_dict(torch.load(CKPT, map_location="cpu"))
model.eval()
tok = BPETokenizer().load(VOCAB_BASIC)


@torch.no_grad()
def generate(prompt, n=40, temperature=0.0, top_k=None, seed=123):
    idx = text_to_token_ids(prompt, tok)
    if temperature == 0:                          # 매번 확률이 가장 높은 token (generate_text_simple)
        idx = generate_text_simple(model, idx, n, T)
    else:                                         # 온도로 나눈 뒤 상위 k개 안에서 확률대로 뽑기
        g = torch.Generator().manual_seed(seed)
        for _ in range(n):
            logits = model(idx[:, -T:])[:, -1, :] / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, -1:]] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=g)
            idx = torch.cat([idx, nxt], dim=1)
    return token_ids_to_text(idx, tok)


@torch.no_grad()
def top_next(prompt, k=5):
    """프롬프트 다음 token 후보 상위 k개와 확률."""
    idx = text_to_token_ids(prompt, tok)
    p = torch.softmax(model(idx[:, -T:])[0, -1], dim=-1)
    v, i = torch.topk(p, k)
    return [(tok.decode([j]), round(x, 3)) for j, x in zip(i.tolist(), v.tolist())]


if __name__ == "__main__":
    prompts = sys.argv[1:] or ["이 영화는", "배우들 연기가", "진짜 최악", "시간 가는 줄", "아이들이 좋아할"]
    for i, p in enumerate(prompts):
        print(f"[프롬프트] {p}")
        print(f"  다음 token 후보: {top_next(p)}")
        print(f"  [항상 1등] {generate(p)!r}")
        print(f"  [뽑기 T=0.8, top-k 50] {generate(p, temperature=0.8, top_k=50, seed=123 + i)!r}")
        print()
