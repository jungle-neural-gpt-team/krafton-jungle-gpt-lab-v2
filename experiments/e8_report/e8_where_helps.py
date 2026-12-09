# -*- coding: utf-8 -*-
"""
우리 GPT 분류기는 어떤 리뷰에서 돕고, 어떤 리뷰에서 안 돕나?
새로 학습하지 않는다. 이미 만든 분류기(final이 저장한 data/e8_classifier.pth)와
같은 분류 train 2만 4천 개로 학습한 TF-IDF(글자 2~4gram, C=3)를 같은 test 1만 개에서 비교한다.
TF-IDF는 글자 조각만 세므로, GPT가 이기는 리뷰 = 문맥(순서 · 앞뒤 관계)이 필요한 리뷰라고 읽는다.

사용 (저장소 루트에서, final을 돌린 폴더에서 실행):
    python experiments/e8_report/e8_where_helps.py data/e8_classifier.pth e8_where_helps_full.json
"""
import json, re, sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "train_tune_optimized"))
from model import GPTModel
from finetune import prepare_for_classification, last_token_logits, load_sentiment_jsonl
from e8_tune_finetune import BACKBONES, load_tokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

CKPT = sys.argv[1] if len(sys.argv) > 1 else "data/e8_classifier.pth"
OUT = HERE / (sys.argv[2] if len(sys.argv) > 2 else "e8_where_helps.json")
N_TRAIN, N_TEST = 24000, 10000
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ck = torch.load(ROOT / CKPT, map_location="cpu", weights_only=True)
c = ck["config"]; bce = c["loss"] == "bce"
model = prepare_for_classification(GPTModel(BACKBONES[c["backbone"]]), num_classes=1 if bce else 2)
model.load_state_dict(ck["model_state_dict"]); model.to(dev).eval()
tok = load_tokenizer(); pad = tok.get_pad_id(); ctx = BACKBONES[c["backbone"]]["context_length"]

tr = load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_train.jsonl", limit=N_TRAIN)
te = load_sentiment_jsonl(ROOT / "data/nsmc_sentiment_test.jsonl", limit=N_TEST)
texts = [r["text"] for r in te]; y = [r["label"] for r in te]
enc = [tok.encode(t)[:ctx] or [pad] for t in texts]

gpt = []
with torch.no_grad():
    for i in range(0, len(enc), 128):
        b = enc[i:i + 128]; L = max(map(len, b))
        x = torch.tensor([e + [pad] * (L - len(e)) for e in b], device=dev)
        lg = last_token_logits(model, x, pad_token_id=pad)
        gpt += ((lg.squeeze(-1) > 0).long() if bce else lg.argmax(-1)).tolist()

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
clf = LogisticRegression(C=3.0, max_iter=2000).fit(vec.fit_transform([r["text"] for r in tr]), [r["label"] for r in tr])
tfidf = clf.predict(vec.transform(texts)).tolist()

groups = {
    "부정어 (않 · 못 · 아니 · '안 ')": lambda t, n: bool(re.search(r"않|못|아니|(^|\s)안\s", t)),
    "앞뒤가 뒤집힘 (지만 · 는데 · 근데 · 그런데 · 하지만)": lambda t, n: bool(re.search(r"지만|는데|근데|그런데|하지만|그러나", t)),
    "ㅋㅋ · ㅎㅎ · ㅠㅠ": lambda t, n: bool(re.search(r"[ㅋㅎ]{2,}|[ㅠㅜ]{2,}", t)),
    "짧은 리뷰 (토큰 10개 이하)": lambda t, n: n <= 10,
    "긴 리뷰 (토큰 41개 이상)": lambda t, n: n > 40,
}
res = {"ckpt": CKPT, "config": c, "n_test": len(y), "overall": {}, "groups": {}, "examples": {}}
def acc(idx, p): return sum(p[i] == y[i] for i in idx) / max(len(idx), 1)
allidx = list(range(len(y)))
res["overall"] = {"gpt": acc(allidx, gpt), "tfidf": acc(allidx, tfidf)}
for name, f in groups.items():
    idx = [i for i in allidx if f(texts[i], len(enc[i]))]
    res["groups"][name] = {"n": len(idx), "gpt": acc(idx, gpt), "tfidf": acc(idx, tfidf), "gap_pp": 100 * (acc(idx, gpt) - acc(idx, tfidf))}
both = sum(gpt[i] == y[i] == tfidf[i] for i in allidx)
g_only = [i for i in allidx if gpt[i] == y[i] != tfidf[i]]; t_only = [i for i in allidx if tfidf[i] == y[i] != gpt[i]]
res["agreement"] = {"둘 다 맞힘": both, "GPT만 맞힘": len(g_only), "TF-IDF만 맞힘": len(t_only), "둘 다 틀림": len(y) - both - len(g_only) - len(t_only)}
res["examples"]["GPT만 맞힘"] = [{"text": texts[i], "label": y[i]} for i in g_only[:12]]
res["examples"]["TF-IDF만 맞힘"] = [{"text": texts[i], "label": y[i]} for i in t_only[:12]]
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"전체: GPT {res['overall']['gpt']:.4f} | TF-IDF {res['overall']['tfidf']:.4f}")
for k, v in res["groups"].items():
    print(f"{k:45s} n={v['n']:5d}  GPT {v['gpt']:.3f}  TF-IDF {v['tfidf']:.3f}  차이 {v['gap_pp']:+.1f}%p")
print(res["agreement"]); print("저장:", OUT)
