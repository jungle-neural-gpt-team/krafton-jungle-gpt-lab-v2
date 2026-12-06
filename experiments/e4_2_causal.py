# -*- coding: utf-8 -*-
"""E4-2 보조: causal mask가 미래 정보를 막는지 숫자로 확인 (직접 짠 MultiHeadAttention 그대로)

  1) 학습된 모델(헤드 4개, 시드 0)의 문장 하나 가중치표 전체 → 대각선 위가 모두 0인가
  2) 입력 64토큰 중 위치 p의 토큰만 바꿨을 때, 위치마다 출력이 얼마나 바뀌나 → p보다 앞은 0이어야 한다
python experiments/e4_2_causal.py  ->  e4_2_report/e4_2_fig8_causal.png
"""
import json, sys
from pathlib import Path
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from _figtitle import head, layout

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e4_2_heads as E  # noqa: E402

for f in ("AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"):
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False

R = json.loads((E.OUT / "e4_2_results.json").read_text())
run = R["runs"]["d128_h4_kv4_s0"]
W = torch.tensor(run["sentence"][0])                     # (H, L, L)
toks = [t.strip() or "␣" for t in R["sentence_tokens"]]
upper = torch.triu(torch.ones_like(W[0]), diagonal=1).bool()
print("대각선 위 가중치 최대값:", W[:, upper].abs().max().item())

torch.manual_seed(0)
mha = E.MultiHeadAttention(128, 128, E.CTX, 0.0, num_heads=4).eval()
x = torch.randn(1, E.CTX, 128)
p = 40
x2 = x.clone(); x2[0, p] = torch.randn(128)              # 위치 40의 토큰만 바꿈
with torch.no_grad():
    d = (mha(x2) - mha(x)).abs().amax(-1)[0]             # 위치별 출력 변화 (최대 절댓값)
print(f"위치 {p} 앞쪽 출력 변화 최대:", d[:p].max().item(), "| 위치", p, "이후:", d[p:].min().item())

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.4]})
ax[0].imshow(W[0], cmap="Blues", vmin=0, vmax=0.5)
ax[0].set_xticks(range(len(toks)), toks, rotation=60, fontsize=7)
ax[0].set_yticks(range(len(toks)), toks, fontsize=7)
ax[0].set(xlabel="보는 토큰 (키)", ylabel="질문하는 토큰 (쿼리)",
          title="학습된 헤드 1의 가중치표 전체\n대각선 위(미래)는 전부 0")
ax[1].bar(range(E.CTX), d.tolist(), color=["#868e96" if i < p else "#2a6fdb" for i in range(E.CTX)])
ax[1].axvline(p - 0.5, color="#c92a2a", lw=1, ls="--")
ax[1].text(p, d.max().item() * 0.95, f" 위치 {p}의 토큰만 바꿈", color="#c92a2a", fontsize=9)
ax[1].set(xlabel="출력 위치", ylabel="출력 변화 (최대 절댓값)",
          title=f"미래 토큰을 바꿔도 과거 출력은 그대로\n위치 0~{p - 1}: 변화 {d[:p].max().item():.1e}")
head(fig, "실험 4. causal mask는 미래 정보를 어떻게 막나?", f"대각선 위(미래) 가중치 최대값 {W[:, upper].abs().max().item():.1f}. 위치 {p}의 토큰만 바꿔도 위치 0~{p - 1}의 출력 변화는 {d[:p].max().item():.1f}. 점수에 −∞ → softmax 뒤 0.")
layout(fig)
fig.savefig(E.OUT / "e4_2_fig8_causal.png", dpi=130)
print("저장: e4_2_fig8_causal.png")
