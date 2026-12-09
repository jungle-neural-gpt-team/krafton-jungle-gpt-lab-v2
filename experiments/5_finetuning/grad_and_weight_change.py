# 미세 튜닝 범위(일부만 학습 vs 전체 학습)에 따른 층별 gradient와 가중치 변화
#   1) 학습 시작 시점: 같은 파운데이션 모델에 같은 배치를 넣고, 동결(last)과 전체(full) 설정에서 층별 gradient 크기를 잰다
#   2) 학습이 끝난 뒤: 저장한 미세 튜닝 모델(clf_last_s1.pt, clf_full_s1.pt)이 사전 학습 가중치에서 층별로 얼마나 바뀌었는지 잰다
#   python experiments/5_finetuning/grad_and_weight_change.py
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from finetune_common import RES, get_sentiment_tokens, make_loaders
from run import BASE, build, load_backbone
from src.finetune import last_token_logits


def group_of(name):
    """파라미터 이름을 층 단위로 묶는다: tok_emb, pos_emb, block0..3, final_norm, out_head"""
    if name.startswith("trf_blocks."):
        return "block" + name.split(".")[1]
    return name.split(".")[0]


def grad_norms(model, batches):
    model.train()
    model.zero_grad()
    for x, y in batches:
        F.cross_entropy(last_token_logits(model, x, 0), y).backward()
    out = {}
    for n, p in model.named_parameters():
        g = group_of(n)
        if p.grad is None:                            # 동결된 파라미터는 gradient를 아예 계산하지 않는다
            out.setdefault(g, None)
        else:
            out[g] = (out.get(g) or 0.0) + p.grad.norm().item() ** 2
    return {g: (v ** 0.5 if v is not None else None) for g, v in out.items()}


def weight_change(name):
    path = os.path.join(RES, f"clf_{name}_s1.pt")
    if not os.path.exists(path):
        return None
    tuned = torch.load(path, map_location="cpu")["model_state_dict"]
    pre = load_backbone({**BASE}, 1).state_dict()
    acc = {}
    for n, w in pre.items():
        if n.startswith("out_head") or n.endswith(".mask") or n not in tuned:
            continue
        g = group_of(n)
        d, b = acc.get(g, (0.0, 0.0))
        acc[g] = (d + (tuned[n] - w).norm().item() ** 2, b + w.norm().item() ** 2)
    return {g: (d ** 0.5) / (b ** 0.5) for g, (d, b) in acc.items()}   # 바뀐 크기 ÷ 원래 크기


if __name__ == "__main__":
    torch.set_num_threads(2)
    d = get_sentiment_tokens()
    tr, _, _ = make_loaders(d, 10000, 100, 100, batch=16, seed=1)
    batches = [b for _, b in zip(range(20), tr)]
    res = {"grad_start": {s: grad_norms(build({**BASE, "scope": s}, 1), batches) for s in ("head", "last", "full")},
           "weight_change": {s: weight_change(s) for s in ("last", "full")}}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    with open(os.path.join(RES, "grad_summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
