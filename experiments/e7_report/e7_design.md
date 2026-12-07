# Day 7 블록 수 실험 설계

## 질문

`n_layers`를 1 → 2 → 4 → 8 → 12로 늘리면 best/final val loss와 train−val gap이 어떻게 변하는가? 이 데이터에서 더 깊은 모델이 실용적 선택인가?

## 가설

- 깊이 2~4에서 val이 바닥을 친다.
- 8/12는 best val을 조금 낮출 수 있지만, 최종 val은 과적합/최적화로 나빠질 수 있다.
- 블록당 파라미터는 약 `12 × 128² ≈ 19.8만`이다.

## 고정 조건

- 데이터: Light (학습 약 100k chars, 검증 약 20k chars, vocab 1000)
- `d_model=128`, `n_heads=4`, `head_dim=32`, `dropout=0.1`
- batch 8, lr `3e-4`, AdamW, weight decay `0.1`, grad clip `1.0`
- 1500 steps, eval every 100 steps, seed 0
- val 배치 16개, 고정 train 배치 1개로 train loss 측정

## 변화 조건

`n_layers = 1, 2, 4, 8, 12`

## 지표

- `best_val`, `final_val`, `best_step`
- `final_train`, `final_train - final_val`
- `params`
- `ms_per_step`

## 절차

1. Light 데이터로 고정 배치와 val 배치를 준비한다.
2. 각 블록 수로 모델을 새로 만들고 1500 step 학습한다.
3. 100 step마다 val loss를 측정하고 best를 기록한다.
4. final val, train−val gap, 파라미터 수, step 시간을 표에 정리한다.

## 해석 기준

- best val이 L8/L12에서 조금 더 낮더라도 final val이 L4보다 나쁠 수 있다.
- L8/L12는 1200 부근에서 best를 찍고 이후 흔들리면 과적합/최적화로 본다.
- L8과 L12의 best 차이는 1개 시드에서 노이즈로 본다.
- L4가 1500까지 개선 중이면 더 긴 학습에서 최적점이 바뀔 수 있다.

## 한계

- 시드 1개, 1500 step, Light 데이터.
- train loss는 전체 평균이 아니라 고정 배치 1개 기준.
- 깊이 효과와 파라미터 수/계산량 효과가 완전히 분리되지 않는다.
