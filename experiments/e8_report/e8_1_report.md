# Day 8 감성 분류 미세 튜닝

사전 학습 백본: Light 10만 자(약 8만 토큰) · 차원 384 · 블록 8 · 헤드 4 · NSMC 리뷰 train 2만 4천 / val 6천 / test 1만

> **한 줄 결론:** 학습 범위 · 데이터 양 · 조기 종료를 바꿔 test 정확도를 65% → 77~80%로 올렸지만, 사전 학습 없는 TF-IDF(81.1%)는 넘지 못했다. lr · dropout은 val loss가 꺾이는 시점만 바꿨고 바닥(약 0.50)은 바꾸지 못했다.

![Day 8 감성 분류 미세 튜닝](e8_overview.png)

## 관찰한 것

1. **같은 설정인데 백본 파일만 바꾸자 test가 3.5%p 달라졌다(80.2 vs 76.8).** 두 백본은 같은 코드 · 설정 · 시드로 각자 사전 학습했고 val loss도 거의 같다(4.7365~4.7405). 사전 학습 val loss만으로는 분류 성능을 예측할 수 없었다.
2. **lr · dropout 9개 조합의 최저 val loss가 0.50~0.56에 몰렸다.** 두 값은 바닥에 도착하는 시점(1~4 epoch)을 바꿨을 뿐이다. lr 2e-4에서 dropout을 0.1 → 0.2로 올리자 최저 시점이 2 → 4 epoch로 늦춰졌다.
3. **train loss는 계속 내려가고 val loss는 2~4 epoch에 멈췄다.** 간격이 0.05 → 0.26으로 벌어져서 조기 종료가 필요했다. 과제 기본 설정(조기 종료 없음)도 2 epoch 뒤 val loss가 0.62 → 0.84로 올랐다.
4. **백본을 8배 키워도(128·2 → 384·8) test가 그대로였다(76.9 vs 76.8).** 사전 학습 데이터(약 8만 토큰)가 분류 데이터(리뷰 2만 4천, 약 50만 자)보다 적어서, 백본이 줄 수 있는 정보가 크기와 상관없이 제한된 것으로 보인다.

![두 설정의 학습 곡선 비교](e8_curve_compare.png)

5. **val loss로 고르냐 val 정확도로 고르냐에 따라 고르는 epoch이 달라졌다.** 80.2% 실행은 val loss가 2 epoch에서 최저(0.433)였다. 그런데 val 정확도가 가장 높은 5 epoch(81.3%)을 골랐고, 그 시점의 val loss는 0.666이었다. 틀린 리뷰에 점점 지나치게 확신하면서 loss만 오르고 정답 수는 유지된 경우다.

## 결과

| 실행 | 백본 | 학습 범위 · 손실 · lr | 분류 train | 고른 기준 | test (%) |
|:--|:--|:--|--:|:--|--:|
| 과제 설정 (맥 CPU) | 384·8 (맥) | 마지막 블록 · CE · 5e-4, 배치 16, 5 epoch | 4,000 | 고정 | 65.0 |
| 과제 기본 백본 (맥) | 128·2 (맥) | 전체 · BCE · 1e-3 · 클리핑 1.0, 배치 32, 5 epoch | 24,000 | val 정확도 | 76.9 (76.8~76.9, 시드 3) |
| **탐색 ① 최적 (Colab T4)** | 384·8 (Colab) | 전체 · BCE · 1e-4 · 클리핑 1.0, 배치 64, 5 epoch | 24,000 | val 정확도 | **80.2** (79.9~80.6, 시드 3) |
| ① 설정 재실행 (Kaggle T4) | 384·8 (Kaggle) | ①과 같음 | 24,000 | 5 epoch 고정 | 76.8 (시드 0) |
| 탐색 ② 최적 (Kaggle T4) | 384·8 (Kaggle) | 전체 · CE · 2e-4 · dropout 0.2 · 클리핑 없음, 배치 64 | 24,000 | val loss (4 epoch) | val 76.2, test 안 잼 |
| TF-IDF 대조군 | 없음 | 글자 2~4gram + 로지스틱 회귀 (C=3) | 6,000 | val | 81.1 |

- 세 데이터 모두 긍정 비율이 0.49~0.51이라 클래스 보정은 하지 않았다(찍기 기준선 50%).
- 탐색 ①은 `e8_tune_finetune.py`, 탐색 ②는 과제 루프를 그대로 쓰는 `e8_assignment_finetune.py`로 돌렸다. 두 탐색은 손실 · 클리핑 · lr · dropout · 고르는 기준이 함께 다르다.

**탐색 ② lr × dropout (Kaggle, Ray Tune, val loss 기준, 최대 8 epoch, patience 2, ASHA)**

| lr \ dropout | 0.1 | 0.2 | 0.3 |
|:--|:--|:--|:--|
| 5e-5 | 0.499 (3 ep, 5 ep까지) | 0.531 (2 ep, 중단) | 0.560 (2 ep, 중단) |
| 1e-4 | 0.521 (2 ep, 중단) | 0.547 (2 ep, 중단) | 0.561 (2 ep, 중단) |
| 2e-4 | 0.513 (2 ep, 4 ep까지) | **0.496 (4 ep, 6 ep까지)** | 0.564 (1 ep, 중단) |

값은 최저 val loss, 괄호는 그 epoch과 끝난 epoch이다. "중단"은 ASHA가 2 epoch에 하위 절반을 끊은 것이다.

**탐색 ② 최적 조합의 epoch별 값**

| epoch | 1 | 2 | 3 | 4 | 5 | 6 |
|:--|--:|--:|--:|--:|--:|--:|
| train loss | 0.506 | 0.436 | 0.400 | 0.338 | 0.304 | 0.252 |
| val loss | 0.558 | 0.516 | 0.500 | **0.496** | 0.544 | 0.516 |
| val 정확도 (%) | 70.9 | 74.8 | 75.7 | 76.2 | 75.8 | 76.9 |

## 사전 학습 백본

크기는 Day 7 블록 수 실험([e7_report.md](../e7_report/e7_report.md))에서 골랐다. 블록은 8개쯤에서 효과가 멈췄고, 차원은 384~512에서 멈췄다. 512·768은 손실이 더 내려가지 않으면서 step당 1.8~2.5배 느렸다. 헤드는 4와 16이 같았다.

| 실행 | 환경 | best val (step) | 멈춘 step | 시간 | step당 |
|:--|:--|--:|--:|--:|--:|
| `e8_tune_finetune.py pretrain` | 맥 MPS | 4.7365 (475) | 625 | – | – |
| 같은 명령 | Colab T4 | 4.7405 (400) | 550 | 35.8초 | 65ms |
| 같은 명령 | Kaggle T4 | 4.7405 (400) | – | – | – |
| `e8_pretrain_ddp.py` (DDP, GPU 2장 × 배치 4) | Kaggle T4 × 2 | 4.7440 (475) | 625 | 36.0초 | 58ms |
| 참고: 과제 기본 크기 128·2 | 맥 MPS | 4.8815 (1475) | 1500 | – | – |

- 과제의 `GPTModel` · `calc_loss_batch` · Light 설정(배치 8, lr 3e-4, weight decay 0.1, 클리핑 1.0, dropout 0.1)을 그대로 쓰고, 크기와 조기 종료(25 step마다 val 전체, patience 6, 최저 지점 저장)만 바꿨다.
- 네 백본의 차이는 Day 7 시드 흔들림(0.012) 안에 있다. DDP로 배치를 나눠도 같은 학습이 됐다.
- DDP는 step당 약 1.1배 빨랐다. GPU당 시퀀스 4개는 T4에 작은 일이라 기울기 통신 비용이 이득을 상쇄한 것으로 보인다. Colab과 Kaggle로 컴퓨터가 달라 시간은 참고용이다.

## LayerNorm vs RMSNorm

![LayerNorm vs RMSNorm](e8_norm_compare.png)

같은 백본 설정(Light 10만 자 · 384·8 · 시드 0 · 조기 종료)에서 정규화 층(`norm1`, `norm2`, `final_norm`)만 RMSNorm으로 바꿔 사전 학습했다(맥 MPS, `e8_norm_compare.py`).

| | best val (step) | 시간 | 정규화 층 입력의 평균 성분 비율 | 입력 크기(RMS) |
|:--|--:|--:|:--|:--|
| LayerNorm (평균 빼고 크기 맞춤) | 4.7447 (475) | 173초 | 0.25% → 0.12% | 1.4 → 2.4 |
| RMSNorm (크기만 맞춤) | 4.7442 (475) | 160초 | 0.25% → 0.30% | 1.4 → 2.4 |

- **val loss가 같았다(차이 0.0005).** 최저 step도 같고, RMSNorm이 약 7% 빨랐다.
- **숏컷으로 더해지는 값에는 평균 성분이 거의 없었다.** 평균² / x²의 평균이 블록 1부터 final_norm까지 0.3% 이하다. LayerNorm이 빼는 양이 원래 작아서, 빼지 않는 RMSNorm과 결과가 같았던 것으로 보인다.
- 크기(RMS)는 블록을 지날수록 1.4 → 2.4로 커졌다. 정규화가 실제로 하는 일은 이 크기를 맞추는 쪽이다.

## 과제와 다르게 한 것

TODO 두 함수(`prepare_for_classification`, `last_token_logits`), 손실, 과제 루프는 고치지 않았다. 실험 스크립트가 이 함수들을 import해서 쓴다.

| 항목 | 과제 기본 | 이번 실험 |
|:--|:--|:--|
| 백본 크기 | 128·2 | 384·8 |
| 사전 학습 저장 | 5 epoch, 마지막 상태 | 조기 종료, val 최저 상태 |
| 학습 범위 | 마지막 블록 + final_norm + 출력층 | 전체 (함수 실행 후 `requires_grad`를 다시 켬) |
| 분류 데이터 | 4천 / 800 | 2만 4천 / 6천, test 1만 |
| epoch | 3 고정 | 최대 6~8 + 조기 종료 |
| 정확도 측정 | `eval_iter` 배치만 (val 320개) | 전체 |
| 추가 | 없음 | Ray Tune, W&B, DDP 확인 |

## 한계

- 80.2% 실행과 76.8% 재실행은 같은 설정인데 3.5%p 다르다. Colab 실행이 쓴 백본 파일과 스크립트 commit을 확인하지 못했다(Colab 노트북 확인 필요).
- ASHA가 2 epoch에 천천히 배우는 조합(dropout 0.2·0.3, 작은 lr)을 끊어서, 그 조합들은 끝까지 평가되지 않았다.
- 학습 범위 비교(출력층만 59 / 마지막 블록 62 / 전체 68, 과제 기본 백본 · val 정확도)는 3 epoch 고정이라 천천히 배우는 쪽에 불리했을 수 있다.
- 과제 루프에는 클리핑 · 워밍업 · lr 감쇠가 없다. 최적 조합이 5 epoch에 튄 것(0.496 → 0.544)은 고정 lr 때문일 수 있다.
- 탐색 ② 최적 조합의 test는 재지 않았다(Kaggle 할당량).

## 다음 실험

1. 리뷰 텍스트 파일 전체(약 333만 자, Light의 33배)로 사전 학습 → 같은 설정으로 미세 튜닝: 사전 학습 데이터가 분류 데이터보다 많아지면 TF-IDF를 넘는지
2. 과제 루프에 클리핑만 추가해 탐색 ②의 최적 조합 재실행: 클리핑의 효과 분리

## 파일과 재현

| 파일 | 내용 |
|:--|:--|
| `e8_tune_finetune.py` | 백본 사전 학습(조기 종료) + Ray Tune(백본 · 학습 범위 · 손실 · lr) + final |
| `e8_assignment_finetune.py` | 과제 루프 + Ray Tune(lr · dropout) + 조기 종료 + W&B |
| `e8_assignment_finetune_ddp.py`, `e8_pretrain_ddp.py` | DDP 미세 튜닝 · 사전 학습 |
| `e8_baseline_tfidf.py` | TF-IDF 대조군 |
| `e8_norm_compare.py` | LayerNorm vs RMSNorm 사전 학습 비교 |
| `e8_final_e7best_n24k.json`, `e8_tune_trials_e7best_n24k.csv` | 탐색 ① (Colab) 결과 |
| `e8_final.json`, `e8_tune_best.json` | 과제 기본 백본(128·2) 결과 |
| `make_e8_overview.py`, `make_e8_curve_compare.py` | 그림 |

```bash
S=experiments/e8_report
python $S/e8_tune_finetune.py pretrain --backbones e7best                       # 백본
python $S/e8_tune_finetune.py tune --backbones e7best --unfreeze all --losses bce \
  --lrs 1e-4 3e-4 1e-3 --n-train 24000 --n-val 6000 --epochs 6 --batch-size 64 --device cuda
python $S/e8_tune_finetune.py final --device cuda                               # 탐색 ①
python $S/e8_assignment_finetune.py tune --lrs 5e-5 1e-4 2e-4 --drop-rates 0.1 0.2 0.3 \
  --n-train 24000 --n-val 6000 --epochs 8 --monitor val_loss --patience 2 \
  --gpus-per-trial 1 --asha --out-dir /kaggle/working/e8                        # 탐색 ②
python $S/e8_baseline_tfidf.py                                                  # 대조군
python $S/e8_norm_compare.py                                                    # LayerNorm vs RMSNorm
```

Kaggle Python 3.13 + PyTorch 2.11에서는 Ray가 `__main__`의 함수를 직렬화하지 못한다(`cannot pickle 'GenericModule'`). 그래서 `e8_assignment_finetune.py`가 자기 자신을 모듈로 import해서 넘기도록 고쳤다.