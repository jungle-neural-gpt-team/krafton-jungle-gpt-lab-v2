# -*- coding: utf-8 -*-
"""
최종 가중치에서 어텐션과 FFN을 하나씩 꺼 보고 얼마나 나빠지는지 잰다. 새 학습 없음.
  어텐션 끔: 모든 블록의 어텐션이 자기 자신만 보게 mask (위치 사이 정보 이동 없음)
  FFN 끔:    모든 블록의 FFN 출력을 0으로 (숏컷으로 입력만 그대로 지나감)
① 사전 학습 백본: 검증 글의 다음 토큰 손실
② 분류기: test 정확도
학습 때 본 적 없는 상태로 바꾸는 것이므로 "그 부품에 얼마나 의존하나"로 읽는다.

사용 (저장소 루트에서):
    python experiments/e8_report/e8_ablation.py data/e8_backbone_e7best.pth data/e8_classifier.pth e8_ablation.json
"""
import json, sys, torch, torch.nn.functional as F
from pathlib import Path
ROOT = Path.cwd(); HERE = ROOT / "experiments/e8_report"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "train_tune_optimized"))
from model import GPTModel
from finetune import prepare_for_classification, load_sentiment_jsonl
import e8_tune_finetune as m
BB, CL = sys.argv[1], sys.argv[2]; OUT = HERE / (sys.argv[3] if len(sys.argv) > 3 else "e8_ablation.json")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def switch(model, attn_off, ffn_off):
    for b in model.trf_blocks:
        n = b.att.mask.shape[0]
        b.att.mask.copy_((1 - torch.eye(n, device=b.att.mask.device)) if attn_off else torch.triu(torch.ones(n, n, device=b.att.mask.device), 1))
        if hasattr(b.ff, "_h"): b.ff._h.remove(); del b.ff._h
        if ffn_off: b.ff._h = b.ff.register_forward_hook(lambda mod, i, o: torch.zeros_like(o))
CONDS = [("전체", False, False), ("어텐션 끔", True, False), ("FFN 끔", False, True), ("둘 다 끔", True, True)]
res = {"backbone": BB, "classifier": CL, "lm_val_loss": {}, "cls_test_acc": {}}

ck = torch.load(ROOT / BB, map_location="cpu", weights_only=True); cfg = ck["config"]
lm = GPTModel(cfg); lm.load_state_dict(ck["model_state_dict"]); lm.to(dev).eval()
tok = m.load_tokenizer(); T = cfg["context_length"]
ids = tok.encode(open(ROOT / "data/nsmc_lm_val.txt", encoding="utf-8").read()[:20000])
n = (len(ids) - 1) // T
x = torch.tensor(ids[:n * T]).view(n, T).to(dev); y = torch.tensor(ids[1:n * T + 1]).view(n, T).to(dev)
for name, a, f in CONDS:
    switch(lm, a, f)
    with torch.no_grad():
        res["lm_val_loss"][name] = F.cross_entropy(lm(x).flatten(0, 1), y.flatten()).item()

c = torch.load(ROOT / CL, map_location="cpu", weights_only=True); cc = c["config"]; bce = cc["loss"] == "bce"
clf = prepare_for_classification(GPTModel(m.BACKBONES[cc["backbone"]]), num_classes=1 if bce else 2)
clf.load_state_dict(c["model_state_dict"]); clf.to(dev).eval()
te = m.encode_rows(load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_test.jsonl", limit=10000), tok, m.LIGHT_CONFIG["context_length"])
for name, a, f in CONDS:
    switch(clf, a, f)
    res["cls_test_acc"][name] = m.cls_eval(clf, te, tok.get_pad_id(), cc["loss"], dev)[1]
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
print("① 사전 학습 백본, 다음 토큰 val loss (낮을수록 좋음)")
for k, v in res["lm_val_loss"].items(): print(f"   {k:8s} {v:.4f}")
print("② 분류기 test 정확도")
for k, v in res["cls_test_acc"].items(): print(f"   {k:8s} {v:.4f}")
print("저장:", OUT)
