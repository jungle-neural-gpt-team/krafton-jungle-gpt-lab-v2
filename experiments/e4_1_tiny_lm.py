# -*- coding: utf-8 -*-
"""
E4-1 2단계 예비: 단순 언어 모델로 학습 중 attention 추적

과제 GPT(model.py, train.py)가 아직 TODO라서, 이미 구현된 것만으로 실험용 단순 모델을 만든다.
  BPE(Day 2) + GPTDatasetV1(Day 3) + scaled_dot_product_attention(Day 4)
모델: 토큰 임베딩 + 위치 임베딩 -> 멀티헤드 attention 한 층(+ 잔차, LayerNorm) -> 다음 토큰 출력층
데이터: LIGHT (NSMC 학습 텍스트 앞 100,000자, vocab 1,000, max_length = stride = 128, batch 8, lr 3e-4)
조건: 헤드 2 (D 64) / 4 (D 32) x 스케일링 있음 / 없음, seed 0
기록: 평가 때마다 train/val loss, 헤드별 점수 표준편차(스케일링 적용 후, softmax 직전), 몰빵 지표(행별 최대 가중치 평균)
"""
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from attention_practice import scaled_dot_product_attention  # noqa: E402
from bpe import BPETokenizer  # noqa: E402
from configs import LIGHT_DATA, LIGHT_TRAIN  # noqa: E402
from dataset import GPTDatasetV1  # noqa: E402

C, T, VOCAB = 128, 128, 1000
EPOCHS = 25
EVAL_EVERY = 50


class Attn(nn.Module):
    def __init__(self, n_heads, scale):
        super().__init__()
        self.H, self.D, self.scale = n_heads, C // n_heads, scale
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.out = nn.Linear(C, C)
        self.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1))
        self.last = None

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q, k, v = (z.view(b, t, self.H, self.D).transpose(1, 2) for z in (q, k, v))
        if not self.scale:
            q = q * math.sqrt(self.D)  # 함수 안의 ÷sqrt(D)를 상쇄 = 스케일링 없음
        ctx, w = scaled_dot_product_attention(q, k, v, mask=self.mask[:t, :t])
        with torch.no_grad():  # 기록용: softmax 직전 점수(스케일링 반영)와 가중치
            s = (q @ k.transpose(-2, -1)) / math.sqrt(self.D)
            vis = ~self.mask[:t, :t]
            self.last = (s[..., vis].std(dim=-1).mean(0), w[..., t // 2:, :].max(-1).values.mean())
        return self.out(ctx.transpose(1, 2).reshape(b, t, C))


class TinyLM(nn.Module):
    def __init__(self, n_heads, scale):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, C)
        self.pos = nn.Embedding(T, C)
        self.attn = Attn(n_heads, scale)
        self.norm = nn.LayerNorm(C)
        self.head = nn.Linear(C, VOCAB, bias=False)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        x = x + self.attn(x)
        return self.head(self.norm(x))


def loss_of(model, x, y):
    logits = model(x)
    return nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())


def run(n_heads, scale, train_dl, val_batches, seed=0):
    torch.manual_seed(seed)
    m = TinyLM(n_heads, scale)
    opt = torch.optim.AdamW(m.parameters(), lr=LIGHT_TRAIN["learning_rate"], weight_decay=LIGHT_TRAIN["weight_decay"])
    log, n = [], 0
    for _ in range(EPOCHS):
        for x, y in train_dl:
            m.train()
            loss = loss_of(m, x, y)
            opt.zero_grad(); loss.backward(); opt.step(); n += 1
            if n % EVAL_EVERY == 0 or n == 1:
                m.eval()
                with torch.no_grad():
                    vl = sum(loss_of(m, a, b).item() for a, b in val_batches) / len(val_batches)
                    _ = m(val_batches[0][0])
                    std_h, peak = m.attn.last
                log.append({"batches": n, "train": loss.item(), "val": vl,
                            "score_std": [round(v, 3) for v in std_h.tolist()], "peak": peak.item()})
    return log


if __name__ == "__main__":
    tok = BPETokenizer().load(ROOT / LIGHT_DATA["vocab_path"])
    train_txt = (ROOT / "data/nsmc_lm_train.txt").read_text(encoding="utf-8")[: LIGHT_DATA["chars"]]
    val_txt = (ROOT / "data/nsmc_lm_val.txt").read_text(encoding="utf-8")[: LIGHT_DATA["chars"] // 10]
    torch.manual_seed(0)
    train_ds = GPTDatasetV1(train_txt, tok, T, T)
    val_ds = GPTDatasetV1(val_txt, tok, T, T)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=LIGHT_TRAIN["batch_size"], shuffle=True, drop_last=True)
    val_batches = list(torch.utils.data.DataLoader(val_ds, batch_size=LIGHT_TRAIN["batch_size"], drop_last=True))
    print(f"train sequences {len(train_ds)}, batches/epoch {len(train_dl)}, val batches {len(val_batches)}")
    results = {}
    for h in (2, 4):
        for scale in (True, False):
            key = f"H{h}_D{C // h}_{'scale' if scale else 'noscale'}"
            results[key] = run(h, scale, train_dl, val_batches)
            last = results[key][-1]
            print(key, "val", round(results[key][0]["val"], 3), "->", round(last["val"], 3),
                  "| score_std", results[key][0]["score_std"], "->", last["score_std"],
                  "| peak", round(results[key][0]["peak"], 3), "->", round(last["peak"], 3))
    out = Path(__file__).resolve().parent / "e4_report"
    out.mkdir(exist_ok=True)
    json.dump(results, open(out / "e4_1_tiny_lm_results.json", "w"))
