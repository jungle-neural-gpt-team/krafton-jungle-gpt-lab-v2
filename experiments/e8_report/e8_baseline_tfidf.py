# -*- coding: utf-8 -*-
"""
대조군: 단어 빈도(TF-IDF) + 로지스틱 회귀.

사전 학습도 신경망도 없이 같은 NSMC 데이터에서 몇 퍼센트가 나오는지 잰다.
GPT 분류기(e8_final.json)와 같은 train/val/test 분할, 같은 개수를 쓴다.

사용 (저장소 루트에서):
    python experiments/e8_report/e8_baseline_tfidf.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from finetune import load_sentiment_jsonl  # noqa: E402

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, log_loss  # noqa: E402

N_TRAIN, N_VAL, N_TEST = 6000, 2000, 10000


def rows_to_xy(rows):
    return [r["text"] for r in rows], [r["label"] for r in rows]


def main():
    tr = load_sentiment_jsonl(DATA / "nsmc_sentiment_train.jsonl", limit=N_TRAIN)
    va = load_sentiment_jsonl(DATA / "nsmc_sentiment_val.jsonl", limit=N_VAL)
    te = load_sentiment_jsonl(DATA / "nsmc_sentiment_test.jsonl", limit=N_TEST)
    xtr, ytr = rows_to_xy(tr)
    xva, yva = rows_to_xy(va)
    xte, yte = rows_to_xy(te)
    print(f"train {len(xtr)} / val {len(xva)} / test {len(xte)}")

    out = {"n_train": len(xtr), "n_val": len(xva), "n_test": len(xte), "settings": {}}
    best = None
    # 글자 n-gram은 한국어 조사·어미 변화에 강하다. 단어 단위도 같이 본다.
    for name, vec_kw in [
        ("word 1-2gram", dict(analyzer="word", ngram_range=(1, 2), min_df=2)),
        ("char 2-4gram", dict(analyzer="char_wb", ngram_range=(2, 4), min_df=2)),
    ]:
        for C in (0.5, 1.0, 3.0):
            t0 = time.perf_counter()
            vec = TfidfVectorizer(sublinear_tf=True, **vec_kw)
            Xtr = vec.fit_transform(xtr)
            Xva, Xte = vec.transform(xva), vec.transform(xte)
            clf = LogisticRegression(C=C, max_iter=2000)
            clf.fit(Xtr, ytr)

            row = {
                "features": int(Xtr.shape[1]),
                "train_acc": accuracy_score(ytr, clf.predict(Xtr)),
                "train_loss": log_loss(ytr, clf.predict_proba(Xtr)),
                "val_acc": accuracy_score(yva, clf.predict(Xva)),
                "val_loss": log_loss(yva, clf.predict_proba(Xva)),
                "test_acc": accuracy_score(yte, clf.predict(Xte)),
                "test_loss": log_loss(yte, clf.predict_proba(Xte)),
                "sec": round(time.perf_counter() - t0, 1),
            }
            out["settings"][f"{name} C={C}"] = row
            print(f"{name:14s} C={C:<4} 특징 {row['features']:6d} | "
                  f"train {row['train_loss']:.4f}/{row['train_acc']:.4f} | "
                  f"val {row['val_loss']:.4f}/{row['val_acc']:.4f} | "
                  f"test {row['test_loss']:.4f}/{row['test_acc']:.4f}", flush=True)
            # val로 고르고 test는 보고만 한다 (GPT 쪽과 같은 규칙)
            if best is None or row["val_acc"] > best[1]["val_acc"]:
                best = (f"{name} C={C}", row)

    out["best"] = {"name": best[0], **best[1]}
    (HERE / "e8_baseline_tfidf.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\nval 기준 최고: {best[0]} → test acc {best[1]['test_acc']:.4f}")
    print("저장: e8_baseline_tfidf.json")


if __name__ == "__main__":
    main()
