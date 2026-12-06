# ⚠️ 우선순위 변경 (먼저 읽기)

Day 6 리포트의 중심 문장:
> 숏컷을 빼면 기울기가 수천 배 줄지만, LN을 빼면 활성값이 1.7배 커질 뿐이다. 숏컷은 "쌓을 수 있느냐"의 문제이고, LN은 "쌓은 걸 안정적으로 학습하느냐"의 문제다. LN의 효과는 학습을 돌려야 드러난다.

이 문장을 **학습으로 확인하는 실험이 1순위**다. 아래 원래 작업(Day 5 재실험, 블록 1개)은 3순위로 내린다.

## 1순위 — 깊게 쌓은 모델을 실제로 학습시키기 (부품 빼기)

- 모델: `experiments/e6_depth.py`의 `block_forward(self, x, shortcut, ln, ffn, post)`를 그대로 재사용. 임베딩 → 블록 **8개** → final LN → 출력층 (`GPTModel.forward` 미구현이라 `e6_depth.py`처럼 직접 계산).
- 비교 4종: 전체(Pre-LN) / 숏컷 없음 / LN 없음 / Post-LN. (여유 있으면 FFN 없음 추가)
- 조건: Light 설정(`e4_2_heads.py`의 `set_scale("light")` 값: vocab 1,000, 문맥 128, emb 128, 헤드 4, 배치 8, lr 3e-4, AdamW), 1,500스텝, **시드 0 먼저**, 이후 1·2.
- 기록: 100스텝마다 train·val loss, **블록별 기울기 크기**(W_query |grad| 평균), 블록별 출력 표준편차, loss가 NaN/발산하는지, ms/step.
- 판단:
  - 숏컷 없음: loss가 거의 안 내려가면 → "쌓을 수 있느냐" 확인
  - LN 없음 / Post-LN: 학습 중 loss 곡선 흔들림(이웃 스텝 차이)·발산·최종 val이 전체보다 나쁘면 → "안정적으로 학습하느냐" 확인. 차이가 시드 범위 안이면 "이 규모(8블록, 1,500스텝)에선 차이 없음"으로 쓴다
- 산출: `experiments/e6_report/e6_train_ablation.json`, 그림 `e6_fig_train_ablation.png`(왼쪽: val loss 곡선 4개, 오른쪽: 학습 후 블록별 기울기), `e6_report.md`에 섹션 추가(조건 → 관찰 숫자 → 한계).

## 2순위 — 왜 12번 반복하나 (블록 수)

- 전체(Pre-LN) 모델로 `n_layers` = 1 · 2 · 4 · 8 · 12, Light, 시드 0.
- 기록: 최종·최저 val loss, train−val 차이, ms/step, 파라미터 수. 그림: x축 블록 수, y축 val loss + 보조축 없이 옆 칸에 ms/step.
- 예상: 2~4에서 val 바닥, 이후 외우기(train−val 차이 증가). 결과로 "우리 데이터(학습 토큰 약 82k)에선 N번이면 충분, 12번은 데이터가 더 클 때"를 쓴다.

## 3순위 — 아래 원래 작업 (Day 5 재실험, 블록 1개)

시간이 남으면 진행. 시드 0만.

---

# 작업 지시서 (Codex용) — Day 5 실험을 잔차 연결 있는 모델로 다시 돌리기

> 먼저 읽을 것: 레포 루트 `CLAUDE.md`(맥락), `experiments/e5_report/e5_report.md`(Day 5 결과), `experiments/e4_2_heads.py`(Day 5 실험 스크립트), `src/model.py`(사용자가 오늘 구현한 `LayerNorm`·`FeedForward`·`TransformerBlock`).
> 사용자는 한국어로, 결론 먼저·숫자로 보고받기를 원한다. git 커밋·push는 하지 말고 사용자에게 맡긴다.

## 1. 왜 하나

Day 5 모델은 `임베딩 → 직접 짠 MHA 1개 → 출력층`으로 **잔차(숏컷)·LN·FFN이 없었다.** 그 결과 중 두 가지가 "잔차가 없어서"일 수 있다.
- Smoke에서 **어텐션 없는 모델이 최고**(3.32)였다 → 어텐션 출력(V 가중 평균)이 토큰 자기 정보를 덮어썼기 때문이라는 가설.
- Light에서 헤드 1개(5.65)가 어텐션 없음(5.45)보다 나빴다.

**질문: 잔차 연결을 넣으면 Day 5의 "어텐션 손해"가 사라지는가?**

## 2. 모델 3종 (모두 블록 1개, Day 5와 같은 깊이)

| 이름(`--arch`) | 구조 | 목적 |
|---|---|---|
| `mha` (기존) | 임베딩 → MHA → 출력층 | Day 5 기준. **다시 돌리지 말고** `e4_2_results.json`의 기존 값 사용 |
| `mha_res` (신규) | 임베딩 → `x + drop(MHA(LN(x)))` → final LN → 출력층 | **잔차만** 추가한 효과 (FFN 없음 → 파라미터 거의 같음) |
| `block` → 이름 충돌 주의, `userblock` (신규) | 임베딩 → 사용자 `TransformerBlock` 1개 → final LN → 출력층 | 실제 GPT 블록(잔차 + LN + FFN) |

- 신규 2종은 반드시 **`src/model.py`의 `LayerNorm`, `TransformerBlock`**과 `src/attention.py`의 `MultiHeadAttention`을 import해서 쓴다. (기존 `--arch block`의 `MiniGPT`는 예전에 Claude가 짠 코드라 쓰지 않는다.)
- `GPTModel.forward`는 아직 미구현(Day 7 과제)이라 쓰지 말고, 위 순서를 래퍼 클래스에서 직접 계산한다: `tok_emb(idx) + pos_emb(arange(T))` → drop → 블록 → final_norm → out_head.
- **헤드 0(어텐션 없음)**: 어텐션 곁가지를 0으로 둔다. `mha_res`는 `x` 그대로(= 임베딩 → LN → 출력층), `userblock`은 `x + drop(FFN(LN(x)))`만 남긴다.
- cfg는 `e4_2_heads.py`의 `set_scale`이 만드는 값(vocab·context·emb·drop_rate·batch·lr·스텝)을 그대로 쓰고, `n_heads`만 바꾼다. `qkv_bias=False`.

## 3. 돌릴 조합 (총 48회, 노트북 기준 1~2시간 예상)

| 규모 | 헤드 수 | arch | 시드 |
|---|---|---|---|
| Smoke | 0 · 1 · 4 · 16 | `mha_res`, `userblock` | 0 · 1 · 2 |
| Light | 0 · 1 · 4 · 16 | `mha_res`, `userblock` | 0 · 1 · 2 |

- emb는 각 규모 기본값(Smoke 64, Light 128). 스텝 1,500. Day 5와 같은 데이터·평가 방식.
- 시간이 부족하면 시드 0만 먼저 16회 돌리고 보고, 이후 시드 1·2 추가.
- `e4_2_heads.py`에 `PARTS["r"]`(가칭)로 추가하고, 결과는 **기존 json을 덮어쓰지 말고** `experiments/e6_report/e6_residual_results.json`에 저장 (키에 arch·scale·heads·seed 포함, 최종 val loss·best val loss·train loss·ms/step·파라미터 수).

## 4. 산출물

1. 표 (규모별, 시드 평균 ± 범위)

| 헤드 | Day 5 `mha` | `mha_res` | `userblock` |
|---|---|---|---|
| 0 | | | |
| 1 | | | |
| 4 | | | |
| 16 | | | |

2. 그림 `experiments/e6_report/e6_fig_residual.png`: x축 헤드 수(0·1·4·16), y축 최종 val loss, 선 3개(mha/mha_res/userblock), Smoke·Light 2칸. 그림 제목은 왼쪽 위에 "실험 N. 질문?" + "→ 결론(숫자)" 형식 (`experiments/_figtitle.py`의 `head()`, `layout()` 사용). 한글 글꼴은 설치된 것 중 AppleGothic → NanumGothic 순, 대체 글꼴 DejaVu Sans.
3. `experiments/e6_report/e6_report.md`에 "실험: 잔차를 넣으면 Day 5의 어텐션 손해가 사라지나?" 섹션 추가 — **조건 한 줄, 관찰(숫자), 한계** 순서. 판단 기준:
   - `mha_res`에서 헤드 ≥ 1이 헤드 0보다 낮으면(시드 범위 밖) → "Day 5 손해는 잔차 부재 때문" 지지
   - `mha_res`와 `userblock` 차이 → FFN이 더하는 몫
   - 차이가 시드 범위 안이면 "차이 없음"으로만 쓴다

## 5. 하지 말 것

- Day 5 결과 파일(`e4_2_report/`, `e5_report/`) 수정 금지.
- 헤드×크기 격자, Basic, MNIST, KV 공유는 다시 돌리지 않는다 (결론이 잔차와 무관하거나 비용 대비 이득이 작음).
- 블록 수(1·2·4·8·12) 실험은 별개(Day 7, `train.py` 완성 후). 여기서는 블록 1개만.
