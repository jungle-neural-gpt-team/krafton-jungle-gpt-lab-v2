# -*- coding: utf-8 -*-
"""
모델을 키우고 글을 더 읽히면 어떤 리뷰가 좋아지나? (새 학습 없음)
작은 분류기(128 · 2 · 사전 학습 10만 자)와 최종 분류기(384 · 8 · 138만 자)를 같은 test 1만 개에서
리뷰 종류별로 비교한다. TF-IDF(글자 2~4gram, 같은 train 2만 4천)는 참고선.
사용 (저장소 루트에서): python experiments/e8_report/e8_review_types.py
"""
import json, re, sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "train_tune_optimized"))
from model import GPTModel
from finetune import prepare_for_classification, last_token_logits, load_sentiment_jsonl
from e8_tune_finetune import BACKBONES, load_tokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
CKPTS = {"small": "data/e8_classifier.pth", "final": "data/e8_classifier_full.pth"}
tok = load_tokenizer(); pad = tok.get_pad_id()
tr = load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_train.jsonl", limit=24000)
te = load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_test.jsonl", limit=10000)
texts = [r["text"] for r in te]; y = [r["label"] for r in te]
enc = [tok.encode(t)[:128] or [pad] for t in texts]
pred = {}
for name, ck in CKPTS.items():
    c = torch.load(ROOT / ck, map_location="cpu", weights_only=True)
    m = prepare_for_classification(GPTModel(BACKBONES[c["config"]["backbone"]]), num_classes=1)
    m.load_state_dict(c["model_state_dict"]); m.eval(); p = []
    with torch.no_grad():
        for i in range(0, len(enc), 128):
            b = enc[i:i + 128]; L = max(map(len, b))
            x = torch.tensor([e + [pad] * (L - len(e)) for e in b])
            p += (last_token_logits(m, x, pad_token_id=pad).squeeze(-1) > 0).long().tolist()
    pred[name] = p
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
clf = LogisticRegression(C=3.0, max_iter=2000).fit(vec.fit_transform([r["text"] for r in tr]), [r["label"] for r in tr])
pred["tfidf"] = clf.predict(vec.transform(texts)).tolist()
G = {
    "긴 리뷰 (41토큰 이상)": lambda t, n: n > 40,
    "앞뒤가 뒤집힘 (지만 · 는데 · 근데)": lambda t, n: bool(re.search(r"지만|는데|근데|그런데|하지만|그러나", t)),
    "부정어 (않 · 못 · 아니 · 안)": lambda t, n: bool(re.search(r"않|못|아니|(^|\s)안\s", t)),
    "ㅋㅋ · ㅎㅎ": lambda t, n: bool(re.search(r"[ㅋㅎ]{2,}", t)),
    "ㅠㅠ · ㅜㅜ": lambda t, n: bool(re.search(r"[ㅠㅜ]{2,}", t)),
    "평점 언급 (10점 · 1점 · 평점)": lambda t, n: bool(re.search(r"\d+\s*점|평점|별점", t)),
    "물음표 · 반문 (?)": lambda t, n: "?" in t,
    "말줄임 (... · …)": lambda t, n: bool(re.search(r"\.{2,}|…", t)),
    "영어 섞임": lambda t, n: bool(re.search(r"[A-Za-z]{2,}", t)),
    "비속어": lambda t, n: bool(re.search(r"시발|씨발|ㅅㅂ|좆|존나|졸라|개같|병신|ㅄ|쓰레기", t)),
    "짧은 리뷰 (10토큰 이하)": lambda t, n: n <= 10,
    "아주 짧은 리뷰 (3토큰 이하)": lambda t, n: n <= 3,
}
def acc(idx, p): return sum(p[i] == y[i] for i in idx) / max(len(idx), 1)
out = {"overall": {k: acc(range(len(y)), v) for k, v in pred.items()}, "groups": {}}
for g, f in G.items():
    idx = [i for i in range(len(y)) if f(texts[i], len(enc[i]))]
    out["groups"][g] = {"n": len(idx), **{k: acc(idx, v) for k, v in pred.items()}}
json.dump(out, open(HERE / "e8_review_types.json", "w"), ensure_ascii=False, indent=1)
print({k: round(v, 4) for k, v in out["overall"].items()})
for g, v in sorted(out["groups"].items(), key=lambda kv: -(kv[1]["final"] - kv[1]["small"])):
    print(f"{g:28s} n={v['n']:5d} small {v['small']*100:.1f} final {v['final']*100:.1f} ({(v['final']-v['small'])*100:+.1f}) tfidf {v['tfidf']*100:.1f}")
