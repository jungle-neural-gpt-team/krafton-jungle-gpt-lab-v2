# 미세 튜닝한 모델이 어떤 리뷰를 틀리는가 (학습 없음)
#   test 리뷰 1만 개를 분류하고, 리뷰 특징별로 정확도를 비교한다. 특징은 글자 규칙으로만 나눈다.
#   python experiments/5_finetuning/error_analysis.py full_s1
import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from finetune_common import RES, get_sentiment_tokens
from classify import load
from src.finetune import last_token_logits

FEATURES = {
    "아주 짧음 (5 token 이하)": lambda t, n: n <= 5,
    "긴 리뷰 (40 token 이상)": lambda t, n: n >= 40,
    "부정어 포함 (않/안 /없/못)": lambda t, n: bool(re.search(r"않|안 |없|못", t)),
    "앞뒤가 바뀌는 말 (지만/는데/그런데/근데)": lambda t, n: bool(re.search(r"지만|는데|그런데|근데", t)),
    "ㅋ·ㅎ 포함": lambda t, n: bool(re.search(r"[ㅋㅎ]", t)),
    "숫자 포함 (평점 언급 등)": lambda t, n: bool(re.search(r"\d", t)),
}


if __name__ == "__main__":
    torch.set_num_threads(2)
    name = sys.argv[1] if len(sys.argv) > 1 else "full_s1"
    model = load(name)
    d = get_sentiment_tokens()
    rows = d["rows"]["test"][:10000]
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 64):
            chunk = rows[i:i + 64]
            ids = [d["table"][r["text"]][:128] or [0] for r in chunk]
            T = max(len(x) for x in ids)
            x = torch.tensor([s + [0] * (T - len(s)) for s in ids])
            p = torch.softmax(last_token_logits(model, x, 0), dim=-1)
            for r, s, pp in zip(chunk, ids, p):
                k = int(pp.argmax())
                out.append(dict(text=r["text"], label=r["label"], pred=k, conf=pp[k].item(), n=len(s)))
    total = sum(o["pred"] == o["label"] for o in out) / len(out)
    print(f"[{name}] 전체 정확도 {total * 100:.1f}% ({len(out)}개)")
    feat = {}
    for f, rule in FEATURES.items():
        sub = [o for o in out if rule(o["text"], o["n"])]
        a = sum(o["pred"] == o["label"] for o in sub) / max(1, len(sub))
        feat[f] = dict(n=len(sub), acc=a)
        print(f"  {f:28s} {len(sub):5d}개  정확도 {a * 100:5.1f}%  (전체 대비 {(a - total) * 100:+.1f}%p)")
    wrong = sorted([o for o in out if o["pred"] != o["label"]], key=lambda o: -o["conf"])
    lab = {0: "부정", 1: "긍정"}
    print("\n확신하고 틀린 리뷰 상위 15개 (정답 / 예측 / 확신)")
    for o in wrong[:15]:
        print(f"  {lab[o['label']]} / {lab[o['pred']]} {o['conf'] * 100:4.0f}% | {o['text']}")
    by_label = {lab[k]: sum(o["pred"] == o["label"] for o in out if o["label"] == k) /
                max(1, sum(o["label"] == k for o in out)) for k in (0, 1)}
    print("\n정답별 정확도:", {k: f"{v * 100:.1f}%" for k, v in by_label.items()})
    with open(os.path.join(RES, f"errors_{name}.json"), "w", encoding="utf-8") as fp:
        json.dump(dict(total=total, features=feat, by_label=by_label, top_wrong=wrong[:50]), fp, ensure_ascii=False, indent=1)
