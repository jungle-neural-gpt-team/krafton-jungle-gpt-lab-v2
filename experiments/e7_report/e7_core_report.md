# Day 7 핵심 보고서: 학습에서 무슨 일이 일어나는가

## 한 줄 결론

학습은 “블록을 많이 쌓아서 성능이 오르는 일”이라기보다, **모든 위치의 다음 토큰을 맞히는 하나의 스칼라 손실을 만들고, 그 손실의 미분을 거꾸로 계산해 가중치를 조금씩 고치는 일**이야. 블록 수는 이 경로를 몇 번 반복할지를 정하는 값이고, 그래서 파라미터·시간·gradient 흐름이 함께 변해.

![학습 파이프라인과 블록별 gradient 흐름](e7_core_pipeline.png)

## 1. 학습에서 실제로 일어나는 일

1. 배치 `(B, T)`를 가져온다.
2. 순전파로 모든 위치의 logits `(B, T, V)`를 만든다. 각 위치는 “바로 다음 토큰”을 맞혀.
3. 정답 인덱스와 비교해 CE 손실의 스칼라 `L`을 하나 만든다.
4. `L.backward()`로 모든 학습 파라미터의 gradient `.grad`를 채운다.
5. `optimizer.step()`이 AdamW의 `m`, `v`와 bias correction을 거쳐 가중치를 조금 고친다.
6. 다음 배치로 간다. 이 반복이 학습이야.

중요한 점: **역전파 중에 손실 값 `L`은 변하지 않아.** 이미 계산된 스칼라의 미분을 구하는 거야. 손실 값이 변하는 건 다음 배치의 forward 이후야.

잔차 연결은 각 블록에서 `x + f(x)`로 들어가. 역전파에서는 직접 경로와 branch 경로의 gradient가 합쳐져서, 깊은 층에서도 gradient가 급격히 사라지지 않게 돕는 구조야. 우리가 본 L12의 블록별 grad norm이 L1과 비슷한 범위에서 유지된 것도 그 방향과 맞아. 다만 잔차 on/off를 직접 비교하려면 별도 ablation이 필요해.

## 2. 블록 수는 무엇을 바꾸나

블록 수를 늘리면 같은 스텝에서도:

- 블록이 반복하는 경로가 길어져서 **파라미터 수**가 늘어.
- 순전파/역전파 깊이가 커져서 **step 시간**이 늘어.
- 각 블록이 받는 gradient와 최종 손실에 기여하는 방식이 달라져.
- 잔차 덕분에 gradient 흐름이 유지될 수 있지만, 과적합/최적화가 항상 좋아지는 건 아니야.

즉 블록 수는 “성능 다이얼”이라기보다 **용량·계산량·최적화 경로가 같이 바뀌는 설정**이야.

## 고정 조건

| 항목 | 값 |
|---|---|
| 데이터 | Light (학습 약 100k chars, 검증 약 20k chars) |
| vocab_size | 1000 |
| `d_model` / `emb_dim` | 128 |
| `n_heads` | 4 |
| `head_dim` | 32 (`128 / 4`) |
| `context_length` / `block_size` | 128 |
| `n_layers` | 1, 2, 4, 8, 12 (이 실험에서만 변경) |
| `dropout` | 0.1 |
| `qkv_bias` | False |
| `batch_size` | 8 |
| `learning_rate` | 3e-4 |
| optimizer | AdamW |
| `weight_decay` | 0.1 |
| `grad_clip` | 1.0 |
| `steps` | 1500 |
| `eval_every` | 100 |
| 검증 배치 수 | 16 (실제 val 배치 수) |
| seed | 0 |

이 실험에서 바꾸는 값은 **`n_layers` 하나뿐**이야. 나머지 학습/모델 조건은 위 표처럼 고정했어. tiny-batch overfit은 별도 점검이고, L2/배치 2/200 step 조건으로 따로 돌린 거야.

## 3. 실험 결과

Light 데이터, `d128/h4`, context 128, batch 8, lr `3e-4`, AdamW wd `0.1`, clip `1.0`, 1500 steps, seed 0 기준.

| n_layers | best val | final val | best step | final train | final train−val | ms/step |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.9535 | 4.9535 | 1500 | 4.2178 | 0.7357 | 16.4 |
| 2 | 4.8962 | 4.8962 | 1500 | 4.1345 | 0.7617 | 28.1 |
| 4 | 4.8502 | 4.8502 | 1500 | 3.7644 | 1.0862 | 48.8 |
| 8 | 4.8203 | 4.8728 | 1200 | 3.5447 | 1.3281 | 98.9 |
| 12 | 4.8172 | 4.8666 | 1200 | 3.3798 | 1.4868 | 139.1 |

- best val은 L12가 가장 조금 낮지만, final val은 L4가 가장 낮아.
- L8/L12는 1200 step에서 best를 찍고 이후 val이 다시 올라가.
- train−val gap은 깊어질수록 커져. L1 0.736 → L12 1.487.
- L12는 L1보다 파라미터 약 5.6배, step 시간 약 8.5배야.
- 이 실험의 주 지표는 val loss이고, 파라미터/시간은 비용 지표로 봐야 해.

## 4. gradient 흐름 점검

같은 배치 한 번, 한 step으로 블록별 파라미터 grad norm을 쟀어.

- L1 블록0: `0.1295`
- L12 블록0: `0.1402`
- L12 블록11: `0.1271`
- 전체 grad norm: L1 `0.3873` → L12 `0.5933`

깊이가 늘어도 블록별 grad norm이 갑자기 0으로 가지 않았어. 이 배치/한 step에서는 잔차가 깊은 층의 gradient를 어느 정도 유지하는 방향과 일치해. 다만 이건 “잔차 효과 증명”이 아니라 **현재 구조에서의 관찰**이야.

## 5. 블록 수를 어떻게 정할까

지금 데이터/설정에서는 **L4를 실용적 출발점**으로 보는 게 안전해.

- final val이 가장 낮아: `4.8502`
- 1500 step에서 아직 개선되고 있어: 더 길게 하면 더 좋아질 수 있어.
- L8/L12는 best val은 조금 낮지만 final val이 더 나빠서, 지금 조건에서는 “최종 모델”로 바로 고르기엔 근거가 부족해.
- L8/L12를 쓰려면 시드 1/2 반복, 더 긴 학습, dropout/weight decay 조정, 조기 종료 중 최소 하나가 필요해.

정할 때 기준은 best val 하나가 아니라 **final val + train−val gap + 비용**이야. 같은 스텝에서 best만 보면 깊은 쪽이 좋아 보일 수 있지만, 실제 학습에서 쓰는 시점은 보통 best/early stopping이라 최종 성능과 비용을 같이 봐야 해.

## 6. 한계

- 시드 1개, Light 100k자, 1500 step.
- gradient 점검은 1 step/1 배치야.
- 잔차 on/off ablation과 시드 반복은 아직이야.
- Basic 데이터/더 큰 scale에서는 결론이 바뀔 수 있어.

## 재현

```bash
python experiments/e7_report/grad_flow.py
python experiments/e7_report/make_core_figure.py
```

원시 결과: `experiments/e7_report/e7_grad_flow.json`, `experiments/e7_report/e7_block_runs.json`
