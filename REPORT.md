# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | | | | | |
| Light | 1000 | 64 | | | | | |
| Basic | 3000 | 128 | | | | | |

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

### 4.1 한 변수 통제 실험 (선택 심화)

> 과제 Light 설정을 기준선으로 두고, **1단계 사전 실험(데이터)**으로 후보를 좁힌 뒤, **2단계 학습 실험**에서 Val loss와 분류 정확도로 최종 결정한다.

설계: [`experiments/experiments_design.md`](experiments/experiments_design.md) · 순서: vocab_size → max_length → stride (앞의 값이 뒤의 기준이 됨)

**1단계 사전 실험 (✅ 완료, `bpe.py`·`dataset.py`만 사용)**

| 실험 | 핵심 질문 | 데이터 기준 결론 | 근거 | 보고서 |
|---|---|---|---|---|
| E1 vocab_size | 어휘 크기는 무조건 크게 잡는 것이 좋은가? | **1,000** | 300 → 1,000에서 리뷰당 토큰 63.3 → 30.2개 (−52%). 대신 BPE 학습 약 13배, 인코딩 약 9배 | [E1](experiments/e1_report/e1_report.md) |
| E2 max_length | 초기값은 어떻게 정하는가? | **128** | 분류 리뷰의 99%가 124토큰 이하 → 128이면 99.4%가 잘리지 않음. 256은 +0.6%p에 padding 88% | [E2](experiments/e2_report/e2_report.md) |
| E3 stride | 입력 시퀀스끼리 겹치게 둘 것인가? | **= max_length (겹침 없음)** | 겹침으로 늘어난 입력 시퀀스는 새 데이터가 아니라 같은 토큰 반복 (1/2배 → 2회). stride가 같으면 max_length와 무관하게 학습 횟수가 같음 | [E3](experiments/e3_report/e3_report.md) |

**2단계 학습 실험 (⏸ 모델 구현 후)**

max_length와 stride를 2×2로 함께 학습한다 (vocab 1,000 고정, Light 텍스트, batch 8).

| 조합 (max_length / stride) | 1 epoch 학습 횟수 | Train loss | Val loss | train-val 격차 | 분류 정확도 |
|---|---:|---:|---:|---:|---:|
| ① 64 / 64 (기준선 = 위 Light) | 160 | | | | |
| ② 64 / 32 (50% 겹침) | 320 | | | | |
| ③ 128 / 128 | 80 | | | | |
| ④ 128 / 64 (50% 겹침) | 160 | | | | |

- 길이 효과는 학습 횟수가 같은 ①과 ④로, 겹침 효과는 같은 행끼리(①↔②, ③↔④) 비교한다.
- 이후 실험(E4 embedding_dim, E5 batch_size, E6 epoch, E7 미세 튜닝 범위, E8 생성 설정)도 같은 방식으로 이 절에 추가한다.
- 한계: 1단계 결론은 데이터 기준 초기값이며, 모델 성능으로는 아직 확인하지 않았다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| | | | | |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| | | | |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
