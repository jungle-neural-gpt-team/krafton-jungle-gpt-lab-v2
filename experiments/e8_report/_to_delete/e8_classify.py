# -*- coding: utf-8 -*-
"""
final 단계에서 저장한 분류기로 리뷰 하나를 긍정/부정으로 판정한다.

src/finetune.py의 classify_review(교재 6.8)와 last_token_logits(학생 구현)를 그대로 쓴다.
classify_review는 라벨만 돌려주므로, 확률은 같은 logits에 softmax/sigmoid를 걸어 따로 구한다.

먼저 final 단계를 실행해 data/e8_classifier.pth를 만들어야 한다:
    python experiments/e8_report/e8_tune_finetune.py final

사용:
    python experiments/e8_report/e8_classify.py                       # 대화형
    python experiments/e8_report/e8_classify.py "연기도 좋고 연출도 훌륭했다"
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "src"))

from bpe import BPETokenizer  # noqa: E402
from configs import LIGHT_CONFIG, LIGHT_DATA  # noqa: E402
from finetune import classify_review, last_token_logits, prepare_for_classification  # noqa: E402
from model import GPTModel  # noqa: E402

BACKBONES = {
    "light": {**LIGHT_CONFIG},
    "e7best": {**LIGHT_CONFIG, "emb_dim": 384, "n_layers": 8, "n_heads": 4},
}
CKPT = DATA / "e8_classifier.pth"


def load_classifier(device):
    if not CKPT.exists():
        sys.exit(f"{CKPT} 없음. 먼저 final 단계를 실행하세요:\n"
                 f"  python experiments/e8_report/e8_tune_finetune.py final")
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    conf = ck["config"]
    model = GPTModel(BACKBONES[conf["backbone"]])
    model = prepare_for_classification(model, num_classes=1 if conf["loss"] == "bce" else 2)
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device).eval(), conf


def positive_prob(text, model, tok, device, loss_kind, pad_id):
    """classify_review와 같은 전처리로 logits을 구한 뒤 긍정 확률만 꺼낸다."""
    ids = tok.encode(text)[:model.pos_emb.weight.shape[0]]
    ids = ids or [pad_id]
    x = torch.tensor(ids, device=device).unsqueeze(0)       # (1, T)
    with torch.no_grad():
        logits = last_token_logits(model, x, pad_id)         # (1, C)
    if loss_kind == "bce":
        return torch.sigmoid(logits.squeeze(-1)).item()
    return torch.softmax(logits, dim=-1)[0, 1].item()


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(str(ROOT / LIGHT_DATA["vocab_path"]))
    pad_id = tok.get_pad_id()
    model, conf = load_classifier(device)
    print(f"backbone={conf['backbone']} unfreeze={conf['unfreeze']} loss={conf['loss']} "
          f"lr={conf['lr']} device={device}")

    def judge(text):
        p = positive_prob(text, model, tok, device, conf["loss"], pad_id)
        if conf["loss"] == "bce":
            label = "긍정" if p > 0.5 else "부정"
        else:
            label = classify_review(text, model, tok, device, pad_token_id=pad_id)  # 교재 6.8
        print(f"  {label}  (긍정 {p:.3f} / 부정 {1 - p:.3f})")

    if len(sys.argv) > 1:
        judge(" ".join(sys.argv[1:]))
        return
    print("리뷰를 입력하세요. 빈 줄이나 :q 로 종료.")
    while True:
        try:
            line = input("\n리뷰> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line or line == ":q":
            break
        judge(line)


if __name__ == "__main__":
    main()
