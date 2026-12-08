# REPORT — mini GPT LLM 구현

Byte-level BPE부터 GPT 사전 학습, NSMC 감성 분류까지 연결했다. 전체 테스트 84개를 통과했다. Light에서는 전체 층 분류 미세 튜닝으로 검증 리뷰 800개 중 일부 층 학습보다 22개를 더 맞혔다. 별도의 부정 표현 평가에서는 문장 20쌍 중 14쌍에서 긍정 확률이 기대 방향으로 바뀌었다. [일자별 실험 목록](experiments/README.md)

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 제출 시 기입 | 제출 시 기입 | 제출 시 기입 | 일자별 브랜치에서 구현·테스트·실험 기록을 검토 |

---

## 1. 전체 흐름

대표 텐서 모양은 `python tools/selfcheck.py --day 7 --trace`로 확인한다.

```text
텍스트 → UTF-8 바이트 → BPE 토큰 ID (B, T)
  → 토큰·위치 임베딩 (B, T, C)
  → TransformerBlock들 (인과적 멀티헤드 어텐션, FeedForward)
  → final_norm (B, T, C)
    ├─ 어휘 출력층 (B, T, V) → 다음 토큰 loss와 이어 쓰기
    └─ 분류 출력층 (B, T, 2) → 마지막 유효 위치 (B, 2) → 감성 분류
```

사전 학습은 각 토큰 위치에 원문의 다음 ID를 정답으로 둔다. 분류에서는 리뷰 하나에 레이블 하나를 두고, 마지막 유효 위치의 긍정·부정 점수에 cross-entropy를 적용한다.

---

## 2. 핵심 구현

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

UTF-8 바이트에서 시작해 자주 인접하는 쌍을 새 토큰으로 병합한다. 학습한 병합 순서로 입력을 인코딩하고, 디코딩할 때 토큰의 바이트를 이어 붙인다. [Day 2 실험](experiments/day02/e1_tokenizer_report.md)

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

입력 창과 정답 창의 길이를 맞추고 정답의 시작을 한 토큰 민다. `stride`가 다음 샘플의 시작점을 정한다. 입력 ID는 토큰 임베딩과 위치 임베딩의 합으로 바뀐다. [Day 3 실험](experiments/day03/day3_stride_report.md)

### 2.3 Attention (single-head, causal multi-head)

Q와 K의 내적을 헤드 차원의 제곱근으로 나눈 뒤 미래 위치를 가리고 softmax를 적용한다. 각 헤드의 Value 가중합을 구해 같은 토큰 위치에서 이어 붙이고 `out_proj`로 섞는다. [Day 5 실험](experiments/day05/head_attention_report.md)

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

블록의 어텐션과 FeedForward에 정규화된 입력을 사용하고 각 결과를 앞선 벡터에 더한다. 사전 학습 loss에서는 `[B, T, V]`의 앞 두 축과 `[B, T]` 정답을 같은 순서로 펼친다. Greedy 생성에서는 마지막 위치의 최대 점수 ID를 추가하고 다음 호출에 최근 문맥만 넣는다. [Day 6 블록 실험](experiments/day06/block_components_report.md) · [Day 7 실험](experiments/day07/pretraining_report.md)

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

어휘 출력층을 2개 클래스 출력층으로 교체하고, 마지막 TransformerBlock·`final_norm`·분류 head를 학습 대상으로 삼는다. 오른쪽 padding을 건너뛰고 각 리뷰의 마지막 유효 위치를 선택한다. 전부 padding인 경우 과제 규칙에 따라 위치 0을 쓴다.

---

## 3. 검증 결과

- 전체 `python tools/selfcheck.py --all`에서 84개 통과. Day 8 개별 selfcheck에서 11개 통과.
- Day 7 노트북의 초기 loss는 `5.861`, 어휘 300개의 균등 확률 기준은 `5.704`였다.
- 인과 마스크를 적용하면 대각선 위의 어텐션 가중치가 0이고, 미래 토큰을 바꿔도 이전 위치의 출력이 같음을 테스트했다.
- 작은 배치에서 200회 학습 루프를 반복해 loss가 `5.7183 → 0.0030`으로 감소했다.

---

## 4. 규모별 실행

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 기본 1에폭 사전 학습과 분류 연결 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 | 기본 5에폭 사전 학습과 분류 | 7.0827 → 5.2177 | 7.0803 → 5.4171 |
| Basic | 3000 | 128 | — | — | 선택 범위. 이번 CPU 실행은 Light까지 진행 | — | — |

- 로컬 Docker CPU 1스레드를 사용했다. Smoke 표의 loss는 노트북 step 0과 60의 중간 로그이고, Light loss는 전체 로더의 시작·종료 배치 loss 평균이다. [Smoke 그래프와 상세 결과](experiments/day07/pretraining_report.md) · [Light loss 그래프](experiments/day08/light_pretraining.png)
- Light에서 `이 영화는`을 입력하고 40토큰을 greedy로 생성했다. 출력에는 `이 영화는지않는 이영화`처럼 읽을 수 있는 부분과 어색한 연결, 대체 문자가 함께 나타났다.
- 분류는 Smoke의 리뷰 학습 2,000개·검증 500개·길이 32·2에폭과 Light의 4,000개·800개·길이 64·3에폭을 사용했다. 종료 검증 loss·정확도는 Smoke 일부 `0.7143·48.80%`, Light 일부 `0.7082·60.50%`, Light 전체 `0.6617·63.25%`였다. Light 전체 학습 모델은 `전개가 지루하고 결말도 실망스러웠어요.`를 부정으로 분류했다. [Day 8 실험과 예측 예시](experiments/day08/sentiment_report.md)
- Light의 학습 범위를 넓히자 정확도가 2.75%p 높아졌고 CPU 학습 시간은 `45.13초 → 59.80초`로 늘었다. 이 비교는 같은 초기값과 데이터에서 실행한 한 시드의 결과다. [미세 튜닝 범위 비교](experiments/day08/sentiment_report.md#e3--light의-일부-층과-전체-층-미세-튜닝)
- 후속 실험에서는 `않았다`를 붙인 뒤 긍정 확률이 기대 방향으로 바뀌는지 확인했다. 긍정 표현을 부정한 경우 `8/10쌍`에서 하락했고 중앙값은 `−20.20%p`였다. 부정 감성 표현을 부정한 경우 `6/10쌍`에서 상승했고 중앙값은 `+3.35%p`였다. 이 수치는 손으로 만든 문장 20쌍에서의 반응을 나타낸다. [부정 표현 실험과 전체 수치](experiments/day08/sentiment_report.md#후속-실험--부정-표현과-긍정-확률)

### VS Code에서 직접 이어 쓰기

VS Code로 기존 Docker 컨테이너에 연결한 뒤 `/workspace`의 통합 터미널에서 실행한다.

```bash
cd /workspace
python -m tools.generate_text
```

`입력>`에 `이 영화는 정말`처럼 문장 앞부분을 넣으면, 저장된 Light 사전 학습 체크포인트가 이어 쓴 토큰 40개를 보여 준다. 다른 문장을 이어서 입력하거나 `/quit`로 종료할 수 있다. 길이는 `--max-new-tokens`로 조절한다. Light는 한 번에 최근 64토큰을 문맥으로 사용한다. 작은 NSMC 사전 학습 모델의 출력에는 반복, 어색한 연결, UTF-8 대체 문자가 나타날 수 있다.

필요한 파일은 `data/day08_light_ckpt.pth`와 제공 Light 어휘 `data/nsmc_bpe_vocab_light.json`이다. 체크포인트를 준비하는 방법은 [Day 8 재현 절차](experiments/day08/sentiment_report.md#재현)에 있다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Day 8 구현 전 분류 테스트 7개 실패 | `[5, 6, 7, 0]` | 기대한 마지막 유효 위치는 인덱스 2 | 분류 head 준비와 위치 선택 함수가 TODO 상태 | 11개 Day 8 테스트 통과 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 6.5~6.7, Codex | 분류 head·마지막 유효 위치 구현, Smoke·Light 실행과 학습 범위 비교, 보고서 작성 | 과제 스텁과 교재의 분류 방식을 대조 | Day 8 selfcheck와 전체 테스트를 컨테이너에서 실행 |
| Day 7, Codex | 세 함수의 전체 구현, 추가 체크포인트 평가와 보고서 정리 | Day 7 개념 학습과 실습 계획 작성 | 사용자가 VS Code에서 Smoke 1·3·10에폭을 직접 실행하고 결과를 확인 |

Day 8의 두 TODO 함수 전체와 실험 스크립트는 Codex가 작성했다. 부정 표현 실험에서 사용자가 문맥에 대한 사전 가설을 제시했고, Codex가 문장 쌍 설계·평가·수치 기록과 대화형 생성 도구 작성을 지원했다. 일자별 협업 범위는 각 실험 보고서에 기록했다.

---

## 7. 회고

- Day 7 실험에서 에폭이 늘면서 다음 토큰 예측과 UTF-8 디코딩 결과가 서로 다른 속도로 개선되는 모습을 확인했다.
- Day 8 개념 학습에서 동결된 층도 사전 학습 가중치로 입력마다 계산한다는 점, 리뷰의 마지막 유효 위치에서 분류 점수를 고르는 이유를 확인했다.
- 후속 실험에서는 검증 정확도와 함께 어떤 문장 변화에 점수가 반응하는지 확인했다. 문장 쌍을 더 다양하게 만들면 같은 반응이 반복되는지 비교할 수 있다.
