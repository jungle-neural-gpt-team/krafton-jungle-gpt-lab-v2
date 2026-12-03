## E2·E3 사전 분석 — Max Length와 Stride에 따른 데이터셋 구성

### 1. 분석 목적

`max_length`와 `stride`를 변경하여 학습 샘플 수와 샘플 간 중복 정도가 어떻게 달라지는지 확인한다.

이번 분석은 모델 학습 전 데이터셋 구성에 대한 사전 측정이며, 모델의 예측 성능을 평가하는 실험은 아니다.

### 2. 실험 조건

- Max Length: 32 / 64 / 128 / 256
- Stride Ratio: 0.25 / 0.50 / 0.75 / 1.00
- Stride: `max_length × stride_ratio`
- Overlap Tokens: `max_length - stride`
- Overlap Ratio: `overlap_tokens / max_length`
- Batch Size: 32

### 3. 데이터셋 구성 결과

| Max Length | Stride | Overlap Tokens | Sample Count | Batch Count |
|---:|---:|---:|---:|---:|
| 32 | 8 | 24 | 142,404 | 4,451 |
| 32 | 16 | 16 | 71,202 | 2,226 |
| 32 | 24 | 8 | 47,468 | 1,484 |
| 32 | 32 | 0 | 35,601 | 1,113 |
| 64 | 16 | 48 | 71,200 | 2,225 |
| 64 | 32 | 32 | 35,600 | 1,113 |
| 64 | 48 | 16 | 23,734 | 742 |
| 64 | 64 | 0 | 17,800 | 557 |
| 128 | 32 | 96 | 35,598 | 1,113 |
| 128 | 64 | 64 | 17,799 | 557 |
| 128 | 96 | 32 | 11,866 | 371 |
| 128 | 128 | 0 | 8,900 | 279 |
| 256 | 64 | 192 | 17,797 | 557 |
| 256 | 128 | 128 | 8,899 | 279 |
| 256 | 192 | 64 | 5,933 | 186 |
| 256 | 256 | 0 | 4,450 | 140 |

### 4. 결과 해석

#### 4.1 Max Length에 따른 변화

동일한 Stride Ratio 0.5에서 Max Length를 32에서 256으로 늘린 결과다.

- Sample Count: 71,202 → 8,899
- Batch Count: 2,226 → 279

Max Length가 증가하면서 한 샘플에 포함되는 토큰 수가 증가하고, 생성되는 샘플 수는 감소했다.

#### 4.2 Stride에 따른 변화

Max Length 128을 기준으로 비교했다.

- Stride 32: Overlap 96, Sample Count 35,598
- Stride 64: Overlap 64, Sample Count 17,799
- Stride 96: Overlap 32, Sample Count 11,866
- Stride 128: Overlap 0, Sample Count 8,900

Stride가 작아질수록 샘플 간 중복이 증가하고 Sample Count도 증가했다.

반대로 Stride가 커질수록 중복이 감소하고 Sample Count도 감소했다.

#### 4.3 데이터 구성에 따른 Trade-off

- 중복이 많으면 이전 샘플의 문맥을 다음 샘플에서도 활용할 수 있다.
- 중복이 많아질수록 반복적으로 학습하는 토큰이 증가한다.
- 샘플 수가 증가하면 학습 스텝과 연산 비용도 증가할 수 있다.
- Max Length가 증가하면 더 긴 문맥을 학습할 수 있지만 메모리와 어텐션 연산 비용도 증가할 수 있다.

따라서 Sample Count만으로 최적의 Max Length와 Stride를 결정할 수 없다.

### 5. 후속 실험 계획

**E2 — Max Length 선정**

- Max Length: 32 / 64 / 128 / 256
- Stride: Max Length와 동일하게 설정
- 측정: Sample Count, Batch Count, 학습 시간, 메모리, Training Loss, Validation Loss

**E3 — Stride 선정**

- E2에서 선택한 Max Length 고정
- Stride Ratio: 0.25 / 0.50 / 0.75 / 1.00
- 측정: Sample Count, Overlap Tokens, 학습 시간, 메모리, Training Loss, Validation Loss

### 6. 현재 분석의 한계

- 현재 결과는 데이터셋 생성에 따른 샘플 수와 배치 수만 측정했다.
- 실제 모델 학습 성능과 Validation Loss는 측정하지 않았다.
- 중복 토큰이 모델의 예측 성능에 미치는 영향은 확인하지 못했다.
- Max Length에 따른 메모리 사용량과 학습 시간도 추가 측정이 필요하다.

따라서 현재 결과는 E2·E3의 실험 조건을 선정하기 위한 사전 분석으로 활용하고, 최종 설정은 모델 학습 및 검증 결과를 통해 결정한다.