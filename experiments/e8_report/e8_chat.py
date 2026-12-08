# -*- coding: utf-8 -*-
"""
사전 학습한 backbone으로 직접 입력한 문장을 이어 쓰게 해 보는 대화형 도구.

이 모델은 NSMC 리뷰로 학습한 순수 LM이라 질문에 답하지 않는다.
앞 문장을 이어 쓰는 것만 한다. 생성 품질을 눈으로 확인하는 용도다.

사용 (저장소 루트에서):
    python experiments/e8_report/e8_chat.py                    # light, greedy
    python experiments/e8_report/e8_chat.py --backbone e7best --temperature 0.8 --top-k 40

프롬프트 안에서 쓰는 명령:
    :t 0.8      temperature 변경 (0 이면 greedy)
    :k 40       top-k 변경 (0 이면 사용 안 함)
    :n 60       생성할 토큰 수 변경
    :m e7best   backbone 교체 (light / e7best)
    :p          다음 토큰 확률 top-5 표시를 켜고 끔
    :q          종료
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "src"))

from bpe import BPETokenizer  # noqa: E402
from configs import LIGHT_DATA  # noqa: E402
from model import GPTModel  # noqa: E402
from train import generate, text_to_token_ids, token_ids_to_text  # noqa: E402


def load_backbone(name, device):
    path = DATA / f"e8_backbone_{name}.pth"
    if not path.exists():
        sys.exit(f"{path} 없음. 먼저 pretrain 단계를 실행하세요.")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = GPTModel(ck["config"]).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck["config"]["context_length"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="light", choices=["light", "e7best"])
    ap.add_argument("--temperature", type=float, default=0.0, help="0 이면 greedy")
    ap.add_argument("--top-k", type=int, default=0, help="0 이면 사용 안 함")
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()

    device = torch.device(a.device)
    tok = BPETokenizer(vocab_size=LIGHT_DATA["vocab_size"]).load(str(ROOT / LIGHT_DATA["vocab_path"]))
    name = a.backbone
    model, ctx = load_backbone(name, device)
    temp, topk, n_new = a.temperature, a.top_k, a.max_new_tokens

    print(f"backbone={name} device={device} ctx={ctx}")
    print("이 모델은 리뷰를 이어 쓰는 LM이다. 질문에 답하지 않는다.")
    print("명령: :t 0.8  :k 40  :n 60  :m e7best  :q")

    while True:
        try:
            line = input("\n입력> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line == ":q":
            break
        if line.startswith(":t "):
            temp = float(line[3:]);  print(f"temperature={temp}");  continue
        if line.startswith(":k "):
            topk = int(line[3:]);  print(f"top_k={topk}");  continue
        if line.startswith(":n "):
            n_new = int(line[3:]);  print(f"max_new_tokens={n_new}");  continue
        if line.startswith(":m "):
            name = line[3:].strip()
            model, ctx = load_backbone(name, device)
            print(f"backbone={name} ctx={ctx}")
            continue

        ids = text_to_token_ids(line, tok).to(device)
        out = generate(model, ids, max_new_tokens=n_new, context_size=ctx,
                       temperature=temp, top_k=topk if topk > 0 else None)
        tag = "greedy" if temp == 0 else f"T={temp} topk={topk or '-'}"
        print(f"[{name}][{tag}] {token_ids_to_text(out, tok)}")


if __name__ == "__main__":
    main()
