# 교재 방식 [:, -1, :]과 마지막 유효 token 방식의 차이 확인:
#   같은 test 리뷰를 pad 길이만 바꿔서(배치 최대 길이까지만 / 64 / 128) 평가하면 정확도가 바뀌는가?
#   두 모델 모두 마지막 블록 + final_norm + head 학습, 같은 설정. 교재 방식 모델은 항상 128까지 pad해서 학습했다.
#   python experiments/5_finetuning/pad_length_test.py
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from finetune_common import RES, get_sentiment_tokens, make_loaders, trim_collate
from run import build, logits_of
from torch.utils.data import DataLoader


def load(name):
    saved = torch.load(os.path.join(RES, f"clf_{name}.pt"), map_location="cpu")
    m = build(saved["cfg"], 1); m.load_state_dict(saved["model_state_dict"]); m.eval()
    return m, saved["cfg"]


def acc(model, c, ds, pad_to):
    def col(batch):
        x, y = trim_collate(batch)                     # 배치에서 가장 긴 리뷰 길이까지만 남김
        if pad_to:
            x = torch.nn.functional.pad(x, (0, pad_to - x.shape[1]), value=0)
        return x, y
    correct = n = 0
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=64, collate_fn=col):
            correct += (logits_of(model, x, c).argmax(-1) == y).sum().item(); n += len(y)
    return correct / n


if __name__ == "__main__":
    torch.set_num_threads(4)
    d = get_sentiment_tokens()
    _, _, te = make_loaders(d, 100, 100, 10000, trim=False)
    # 64 token 이하 리뷰만 써서, 세 경우 모두 리뷰 내용은 똑같고 뒤에 붙는 pad 개수만 다르게 한다
    ds = torch.utils.data.Subset(te.dataset, [i for i in range(len(te.dataset))
                                              if int((te.dataset[i][0] != 0).sum()) <= 64])
    res = {"n_reviews": len(ds)}
    print(f"test 리뷰 {len(ds)}개 (64 token 이하)", flush=True)
    for name in ("last_s1", "booksave_s1"):
        model, c = load(name)
        res[name] = {lab: acc(model, c, ds, p) for lab, p in
                     [("배치 최대 길이까지만 pad", None), ("64까지 pad", 64), ("128까지 pad", 128)]}
        print(name, {k: f"{v * 100:.1f}%" for k, v in res[name].items()}, flush=True)
    with open(os.path.join(RES, "padtest.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
