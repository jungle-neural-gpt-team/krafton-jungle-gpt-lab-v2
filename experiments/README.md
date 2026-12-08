# 실험 기록

프로젝트 루트에서 실행한다. 각 Day 폴더에는 실행 스크립트와 보고서, 그날 만든 그래프나 측정값을 둔다.

## 현재 실행할 수 있는 실험

| 학습일 | 실험 | 실행 명령 |
|---|---|---|
| Day 2 | [E1 토크나이저 비교](day02/e1_tokenizer_report.md) | `python -m experiments.day02.e1_tokenizer` |
| Day 3 | [Dataset의 stride와 임베딩 차원](day03/day3_stride_report.md) | `python -m experiments.day03.day3_stride` |
| Day 5 | [같은 토큰 자리의 헤드별 어텐션](day05/head_attention_report.md) | `python -m experiments.day05.head_attention` |
| Day 5 | [헤드 수와 입력 길이에 따른 가중치 크기](day05/head_attention_report.md#실험-2--헤드-수와-입력-길이가-가중치-크기에-미치는-영향) | `python -m experiments.day05.head_attention_size` |
| Day 6 | [LayerNorm의 평균과 표준편차가 어텐션에 미치는 영향](day06/layernorm_attention_report.md) | `python -m experiments.day06.layernorm_attention` |
| Day 6 | [FeedForward의 GELU와 TransformerBlock의 잔차 연결](day06/block_components_report.md) | `python -m experiments.day06.block_components` |
| Day 7 | [GPT 사전 학습 검증, Smoke·Light 규모 비교와 에폭 비교](day07/pretraining_report.md) | `python -m experiments.day07.pretraining` |
| Day 7 | [직접 학습한 Smoke 체크포인트의 검증 loss와 한글 생성](day07/pretraining_report.md#e2--같은-smoke-모델의-1에폭과-3에폭-비교) | `python -m experiments.day07.compare_checkpoints` |
| Day 8 | [NSMC 감성 분류와 부분·전체 미세 튜닝 비교](day08/sentiment_report.md) | `python -m experiments.day08.sentiment` |
| Day 8 | [부정 표현을 붙인 리뷰의 긍정 확률 비교](day08/negation_report.md) | `python -m experiments.day08.negation` |

## 다음 단계의 실험 계획

| 실험 | 실행 단계 | 바꿀 값과 고정할 조건 | 측정 |
|---|---|---|---|
| **E1 · 모델 규모** | Day 7의 1에폭 규모 비교, Day 8의 Light 기본 실행 | 과제의 두 기본 모델 설정을 사용한다. 데이터 양·어휘·입력 길이와 모델 설정을 각각 기록한다. | 학습 시간, 파라미터 수, train·validation loss 추이 |
| **E2 · 학습 길이** | Day 7 GPT 학습 후 | 한 규모 안에서 epoch 수만 바꾸고 모델 초기화, 데이터, batch size, 학습률을 맞춘다. | step별 train·validation loss, 총 학습 시간 |
| **E3 · 감성 분류 미세 튜닝 범위** | Day 8 Light | 마지막 Block·정규화 층·분류 head만 학습하는 경우와 전체 학습을 비교했다. 사전 학습 가중치, head 초기화, 데이터 분할을 맞췄다. | 학습 가능한 파라미터 수, 학습 시간, validation loss·정확도 |

- **Day 3의 후속 질문** — 문맥이 더 다양해지면 다음 토큰 예측에 도움이 되는지 궁금할 때, 같은 원본·max_length·batch size에서 stride만 바꾼다. 검증 Dataset과 업데이트 횟수를 맞춰 validation loss와 처리 토큰 수를 비교한다.
- **선택 실험** — E4는 생성 설정이 결과에 미치는 효과를 볼 때, Basic은 Smoke·Light 이후 규모를 키웠을 때의 비용을 볼 때 진행한다. 둘 다 먼저 필요한 모델 기능을 연결하고 비교할 질문이 생겼을 때 기록한다. [팀 로드맵](https://github.com/jungle-neural-gpt-team/krafton-jungle-gpt-lab-v2/blob/main/ROADMAP.md)
