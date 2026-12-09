# 연습문제 2.2: max_length와 stride를 바꿔 가며 DataLoader가 만드는 (입력, 타깃) 확인
import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
from src.bpe import BPETokenizer
from src.dataset import create_dataloader_v1

tokenizer = BPETokenizer().load(os.path.join(ROOT, "data", "nsmc_bpe_vocab_light.json"))   # Day 2 결과와 같은 Light 어휘사전
raw = open(os.path.join(ROOT, "data", "nsmc_lm_train.txt"), encoding="utf-8").read()
text = raw[:200]                       # 앞 리뷰 몇 개만 (약 200자)

token_ids = tokenizer.encode(text)
print(f"텍스트 {len(text)}자 → token {len(token_ids)}개")
print(f"텍스트 앞부분: {text[:60]!r}\n")

def show(tokens):
    return " | ".join(tokenizer.decode([t]) for t in tokens.tolist())

for max_length, stride in [(4, 1), (4, 4), (2, 2), (8, 2)]:
    loader = create_dataloader_v1(text, tokenizer, batch_size=1, max_length=max_length,
                                  stride=stride, shuffle=False, drop_last=False)
    print(f"===== max_length={max_length}, stride={stride} → 줄(샘플) 수 {len(loader.dataset)} =====")
    for n, (inputs, targets) in enumerate(loader):
        if n == 3:
            break
        print(f"[{n}] 입력 shape {tuple(inputs.shape)}  {inputs.tolist()[0]}  →  {show(inputs[0])}")
        print(f"    타깃 shape {tuple(targets.shape)}  {targets.tolist()[0]}  →  {show(targets[0])}")
    print()
