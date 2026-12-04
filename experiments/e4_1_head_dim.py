# -*- coding: utf-8 -*-
"""
E4-1 1단계 사전 실험: head_dim(D) x sqrt(D) 스케일링

전체 GPT 학습 없이, Day 4에 구현한 scaled_dot_product_attention만으로
"D가 크면 점수가 sqrt(D)만큼 커지고 -> softmax가 몰빵 -> 기울기가 작아진다"를 확인한다.

조건: emb_dim C = 128 고정, n_heads = 1 / 2 / 4 / 8 (D = 128 / 64 / 32 / 16),
      스케일링 있음 / 없음. T = 128 (LIGHT context_length), causal mask.

측정
  (1) 초기 상태 (학습 전, 랜덤 입력 X ~ N(0, 1), nn.Linear 대신 표준편차 1 투영 사용):
      - 점수 표준편차 (÷sqrt(D) 전)
      - 몰빵 지표: 행별 최대 attention 가중치의 평균
      - W_q 기울기 크기
  (2) 작은 학습 과제 (이전 토큰 복사: 위치 t의 출력이 x_{t-1}이 되도록 attention 한 층 학습):
      - 같은 배치 개수(= 가중치를 고치는 횟수) 동안의 loss 곡선
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from attention_practice import scaled_dot_product_attention  # noqa: E402

C, T, B = 128, 128, 16
HEADS = [1, 2, 4, 8]
SEED = 0


def causal_mask(t):
    return torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)


class TinyMHA(nn.Module):
    """실험용 멀티헤드 어텐션 한 층. scale=False면 sqrt(D) 나누기를 되돌린다."""

    def __init__(self, n_heads, scale=True, init_std=None):
        super().__init__()
        self.H, self.D, self.scale = n_heads, C // n_heads, scale
        self.W_q = nn.Linear(C, C, bias=False)
        self.W_k = nn.Linear(C, C, bias=False)
        self.W_v = nn.Linear(C, C, bias=False)
        self.out = nn.Linear(C, C, bias=False)
        if init_std is not None:  # 투영 결과의 각 숫자가 표준편차 1 정도가 되도록
            for w in (self.W_q, self.W_k, self.W_v):
                nn.init.normal_(w.weight, std=init_std)

    def split(self, x):  # (B, T, C) -> (B, H, T, D)
        b, t, _ = x.shape
        return x.view(b, t, self.H, self.D).transpose(1, 2)

    def forward(self, x, return_weights=False):
        q, k, v = self.split(self.W_q(x)), self.split(self.W_k(x)), self.split(self.W_v(x))
        if not self.scale:
            q = q * math.sqrt(self.D)  # 함수 안의 ÷sqrt(D)를 상쇄 = 스케일링 없음
        ctx, w = scaled_dot_product_attention(q, k, v, mask=causal_mask(x.shape[1]))
        ctx = ctx.transpose(1, 2).reshape(x.shape[0], x.shape[1], C)
        out = self.out(ctx)
        return (out, w, q, k) if return_weights else out


def init_stats():
    rows = []
    for scale in (True, False):
        for h in HEADS:
            torch.manual_seed(SEED)
            m = TinyMHA(h, scale, init_std=1 / math.sqrt(C))
            x = torch.randn(B, T, C)
            out, w, q, k = m(x, return_weights=True)
            q_raw = q / math.sqrt(m.D) if not scale else q
            score_std = (q_raw @ k.transpose(-2, -1)).std().item()
            max_w = w.max(dim=-1).values[..., T // 2:].mean().item()  # 뒤쪽 절반 행 (볼 토큰이 충분히 많은 행)
            out.pow(2).mean().backward()
            g = m.W_q.weight.grad.norm().item()
            rows.append((scale, h, m.D, score_std, max_w, g))
    return rows


def train_copy(h, scale, n_batches=300, lr=3e-3):
    torch.manual_seed(SEED)
    m = TinyMHA(h, scale, init_std=1 / math.sqrt(C))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    pos = nn.Parameter(torch.randn(T, C) * 0.5)  # 위치 정보 (이전 토큰을 찾으려면 필요)
    opt.add_param_group({"params": [pos]})
    losses = []
    for _ in range(n_batches):
        x = torch.randn(B, T, C)
        target = torch.cat([torch.zeros(B, 1, C), x[:, :-1]], dim=1)  # 위치 t의 정답 = x_{t-1}
        pred = m(x + pos)
        loss = (pred[:, 1:] - target[:, 1:]).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    return losses


if __name__ == "__main__":
    import json
    rows = init_stats()
    print("scale  H   D   score_std  sqrtD  max_weight  Wq_grad")
    for r in rows:
        print(f"{str(r[0]):5}  {r[1]}  {r[2]:3}  {r[3]:8.2f}  {math.sqrt(r[2]):5.1f}  {r[4]:9.3f}  {r[5]:.4f}")
    curves = {}
    for scale in (True, False):
        for h in (1, 4):
            key = f"H{h}_D{C // h}_{'scale' if scale else 'noscale'}"
            curves[key] = train_copy(h, scale)
            print(key, "loss first/last:", round(curves[key][0], 3), round(curves[key][-1], 3))
    out = Path(__file__).resolve().parent / "e4_report"
    out.mkdir(exist_ok=True)
    json.dump({"init": rows, "curves": curves}, open(out / "e4_1_results.json", "w"))
