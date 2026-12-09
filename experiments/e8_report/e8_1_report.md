# Day 8 감성 분류 미세 튜닝

백본: 차원 384 · 블록 8 · 헤드 4 · vocab 1,000 (Light) · NSMC 리뷰 train 2만 4천 / val 6천 / test 1만

> **한 줄 결론:** 미세 튜닝 설정을 그대로 두고 사전 학습 텍스트만 10만 자 → 138만 자로 늘리자 test 정확도가 76.8% → 80.2%로 올라, 사전 학습 없는 TF-IDF(81.1%)에 0.9%p까지 다가갔다. lr · dropout은 val loss가 꺾이는 시점만 바꿨고 바닥(약 0.50)은 바꾸지 못했다.

![Day 8 감성 분류 미세 튜닝](e8_overview.png)

## 데이터

![Day 8 데이터 흐름](e8_data_flow.png)

| 백본 | 사전 학습 train | 사전 학습 val | 미세 튜닝 train / val / test |
|:--|:--|:--|:--|
| Light | `nsmc_lm_train.txt` 앞 10만 자 (리뷰 2,654개의 글) | `nsmc_lm_val.txt` 앞 2만 자 | 분류 train 앞 2만 4천 / 분류 val 앞 6천 / 분류 test 앞 1만 |
| 전체 텍스트 | `nsmc_lm_train.txt` 전부 138만 자 (리뷰 37,782개의 글) | `nsmc_lm_val.txt` 전부 12만 자 | 위와 같음 |

- 사전 학습 텍스트는 `download_data.py`가 **분류 train 리뷰의 글을 앞에서부터 150만 자까지 이어 붙여** 만든다. 분류 val · test 리뷰는 들어가지 않는다.
- 그래서 전체 텍스트 백본은 **미세 튜닝에 쓴 리뷰 2만 4천 개의 글을 사전 학습 때 이미 읽었다**(라벨 없이). test 평가에는 영향이 없지만, 80.2%에는 "미세 튜닝할 리뷰의 글을 미리 읽어 둔 효과"가 함께 들어 있을 수 있다.
- 전체 텍스트 백본은 Basic이 아니다. 데이터 양은 Basic(150만 자 지정, 실제로는 파일 전체)과 같지만, vocab은 Light의 1,000이고 모델은 384·8이다.

## 관찰한 것

1. **사전 학습 텍스트를 14배로 늘리자 test가 3.5%p 올랐다(76.8 → 80.2).** 미세 튜닝 설정(전체 학습 · BCE · 클리핑 1.0 · lr 1e-4 · 5 epoch)은 같고, 백본만 Light 10만 자로 학습한 것과 리뷰 텍스트 전체 138만 자로 학습한 것이 다르다.
2. **Light 백본은 사전 학습 텍스트(10만 자)가 분류 학습 텍스트(리뷰 2만 4천 개, 85만 자)보다 적었다.** 이 조건에서는 백본을 8배 키워도(128·2 → 384·8) test가 같았다(76.9 vs 76.8). 백본이 줄 수 있는 정보가 크기와 상관없이 제한된 것으로 보인다. 전체 텍스트(138만 자)로 학습하자 사전 학습 텍스트가 분류 텍스트보다 많아졌고, 그때 처음으로 백본 차이가 결과에 나타났다.
3. **lr · dropout 9개 조합의 최저 val loss가 0.50~0.56에 몰렸다(Light 백본).** 두 값은 바닥에 도착하는 시점(1~4 epoch)만 바꿨다. lr 2e-4에서 dropout을 0.1 → 0.2로 올리자 최저 시점이 2 → 4 epoch로 늦춰졌다.
4. **train loss는 계속 내려가고 val loss는 2~4 epoch에 멈췄다.** 간격이 0.05 → 0.26으로 벌어져서 조기 종료가 필요했다. 과제 기본 설정(조기 종료 없음)도 2 epoch 뒤 val loss가 0.62 → 0.84로 올랐다.

![두 백본의 학습 곡선 비교](e8_curve_compare.png)

5. **전체 텍스트 백본은 1 epoch부터 val loss가 낮았지만(0.438 vs 0.558), 2 epoch 뒤 가파르게 올랐다(0.85).** 그런데도 val 정확도는 매 epoch 4~5%p 높았다. 최종 epoch은 val 정확도 기준으로 5 epoch(81.3%)을 골랐고, 그 시점의 val loss는 0.666이었다. 틀린 리뷰에 점점 지나치게 확신하면서 loss만 오르고 정답 수는 유지된 경우다.

## 결과

| 실행 | 백본 (사전 학습 텍스트) | 미세 튜닝 | 분류 train | 고른 기준 | test (%) |
|:--|:--|:--|--:|:--|--:|
| 과제 설정 (맥 CPU) | 384·8 (10만 자) | 마지막 블록 · CE · lr 5e-4, 배치 16, 5 epoch | 4,000 | 고정 | 65.0 |
| 과제 기본 크기 백본 (맥) | 128·2 (10만 자) | 전체 · BCE · lr 1e-3 · 클리핑 1.0, 배치 32, 5 epoch | 24,000 | val 정확도 | 76.9 (76.8~76.9, 시드 3) |
| Light 백본 (Kaggle T4) | 384·8 (10만 자) | 전체 · BCE · lr 1e-4 · 클리핑 1.0, 배치 64, 5 epoch | 24,000 | 고정 | 76.8 (시드 0) |
| **전체 텍스트 백본 (Colab T4)** | 384·8 (**138만 자**) | 위와 같음 | 24,000 | val 정확도 | **80.2** (79.9~80.6, 시드 3) |
| 과제 루프 탐색 최적 (Kaggle T4) | 384·8 (10만 자) | 전체 · CE · lr 2e-4 · dropout 0.2 · 클리핑 없음, 배치 64 | 24,000 | val loss (4 epoch) | val 76.2, test 안 잼 |
| TF-IDF 대조군 | 없음 | 글자 2~4gram + 로지스틱 회귀 (C=3) | 6,000 | val | 81.1 |

- 세 데이터 모두 긍정 비율이 0.49~0.51이라 클래스 보정은 하지 않았다(찍기 기준선 50%).
- 전체 텍스트 백본 행은 Colab 노트북(`1208_LLM.ipynb`)의 실행 순서로 확인했다. 전체 텍스트 사전 학습(셀 10)이 `data/e8_backbone_e7best.pth`를 덮어쓴 뒤 탐색(셀 15)과 final(셀 16)이 돌았다.

**과제 루프 탐색: lr × dropout (Light 백본, Kaggle, Ray Tune, val loss 기준, 최대 8 epoch, patience 2, ASHA)**

| lr \ dropout | 0.1 | 0.2 | 0.3 |
|:--|:--|:--|:--|
| 5e-5 | 0.499 (3 ep, 5 ep까지) | 0.531 (2 ep, 중단) | 0.560 (2 ep, 중단) |
| 1e-4 | 0.521 (2 ep, 중단) | 0.547 (2 ep, 중단) | 0.561 (2 ep, 중단) |
| 2e-4 | 0.513 (2 ep, 4 ep까지) | **0.496 (4 ep, 6 ep까지)** | 0.564 (1 ep, 중단) |

값은 최저 val loss, 괄호는 그 epoch과 끝난 epoch이다. "중단"은 ASHA가 2 epoch에 하위 절반을 끊은 것이다.

| 최적 조합 epoch | 1 | 2 | 3 | 4 | 5 | 6 |
|:--|--:|--:|--:|--:|--:|--:|
| train loss | 0.506 | 0.436 | 0.400 | 0.338 | 0.304 | 0.252 |
| val loss | 0.558 | 0.516 | 0.500 | **0.496** | 0.544 | 0.516 |
| val 정확도 (%) | 70.9 | 74.8 | 75.7 | 76.2 | 75.8 | 76.9 |

## 사전 학습 백본

크기는 Day 7 블록 수 실험([e7_report.md](../e7_report/e7_report.md))에서 골랐다. 블록은 8개쯤에서 효과가 멈췄고, 차원은 384~512에서 멈췄다. 512·768은 손실이 더 내려가지 않으면서 step당 1.8~2.5배 느렸다. 헤드는 4와 16이 같았다.

| 실행 | 사전 학습 텍스트 | 환경 | best val (step) | 멈춘 step | 시간 | step당 |
|:--|:--|:--|--:|--:|--:|--:|
| `e8_tune_finetune.py pretrain` | 10만 자 (epoch당 80 step) | 맥 MPS | 4.7365 (475) | 625 | – | – |
| 같은 명령 | 10만 자 | Colab T4 | 4.7405 (400) | 550 | 35.8초 | 65ms |
| `e8_pretrain_ddp.py` (DDP, GPU 2장 × 배치 4) | 10만 자 | Kaggle T4 × 2 | 4.7440 (475) | 625 | 36.0초 | 58ms |
| `--lm-chars 0` (patience 10, 100 step마다 평가) | **138만 자 (epoch당 1,112 step)** | Colab T4 | **3.6309 (6600)** | 8000 | – | – |
| 참고: 과제 기본 크기 128·2 | 10만 자 | 맥 MPS | 4.8815 (1475) | 1500 | – | – |

- 과제의 `GPTModel` · `calc_loss_batch` · Light 설정(배치 8, lr 3e-4, weight decay 0.1, 클리핑 1.0, dropout 0.1)을 그대로 쓰고, 크기 · 조기 종료(최저 지점 저장) · 텍스트 양만 바꿨다.
- 전체 텍스트 행의 val은 val 텍스트도 12만 자로 늘어난 값이라 10만 자 행과 직접 비교하지 않는다. 10만 자는 약 6 epoch, 138만 자는 약 6 epoch에서 최저였다.
- 10만 자 백본 세 개의 차이(최대 0.0075)는 Day 7 시드 흔들림(0.012) 안에 있다. DDP로 배치를 나눠도 같은 학습이 됐다.
- DDP는 step당 약 1.1배 빨랐다. GPU당 시퀀스 4개는 T4에 작은 일이라 기울기 통신 비용이 이득을 상쇄한 것으로 보인다. Colab과 Kaggle로 컴퓨터가 달라 시간은 참고용이다.

## LayerNorm vs RMSNorm

![LayerNorm vs RMSNorm](e8_norm_compare.png)

같은 백본 설정(10만 자 · 384·8 · 시드 0 · 조기 종료)에서 정규화 층(`norm1`, `norm2`, `final_norm`)만 RMSNorm으로 바꿔 사전 학습했다(맥 MPS, `e8_norm_compare.py`).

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
| 사전 학습 텍스트 | 10만 자 | 10만 자, 그리고 전체 138만 자 |
| 사전 학습 저장 | 5 epoch, 마지막 상태 | 조기 종료, val 최저 상태 |
| 학습 범위 | 마지막 블록 + final_norm + 출력층 | 전체 (함수 실행 후 `requires_grad`를 다시 켬) |
| 분류 데이터 | 4천 / 800 | 2만 4천 / 6천, test 1만 |
| epoch | 3 고정 | 최대 6~8 + 조기 종료 |
| 정확도 측정 | `eval_iter` 배치만 (val 320개) | 전체 |
| 추가 | 없음 | Ray Tune, W&B, DDP 확인 |

## 한계

- 전체 텍스트 백본의 사전 학습 텍스트에는 미세 튜닝 train 리뷰 2만 4천 개의 글이 들어 있다(위 "데이터"). Light 백본은 그중 2,654개의 글만 봤다.
- 전체 텍스트 백본은 시드 하나로 한 번만 사전 학습했고, 그 위 미세 튜닝은 lr 3개(1e-3 · 3e-4 · 1e-4)만 탐색했다.
- 전체 텍스트 백본의 최종 epoch은 val 정확도로 골랐다. val loss 기준이었다면 2 epoch을 골랐을 것이다.
- ASHA가 2 epoch에 천천히 배우는 조합(dropout 0.2·0.3, 작은 lr)을 끊어서, 그 조합들은 끝까지 평가되지 않았다.
- 학습 범위 비교(출력층만 59 / 마지막 블록 62 / 전체 68, 과제 기본 크기 백본 · val 정확도)는 3 epoch 고정이라 천천히 배우는 쪽에 불리했을 수 있다.
- 과제 루프에는 클리핑 · 워밍업 · lr 감쇠가 없다. 최적 조합이 5 epoch에 튄 것(0.496 → 0.544)은 고정 lr 때문일 수 있다.

## 다음 실험

1. 전체 텍스트 백본으로 과제 루프 탐색(lr × dropout)을 다시 돌려, val loss 바닥이 0.50보다 내려가는지 확인
2. 분류 train을 13.8만 개 전부 사용: TF-IDF(81.1%)를 넘는지
3. Basic(vocab 3,000 · 150만 자): vocab 크기의 효과

## 파일과 재현

| 파일 | 내용 |
|:--|:--|
| `e8_tune_finetune.py` | 백본 사전 학습(조기 종료, `--lm-chars`) + Ray Tune(백본 · 학습 범위 · 손실 · lr) + final |
| `e8_assignment_finetune.py` | 과제 루프 + Ray Tune(lr · dropout) + 조기 종료 + W&B |
| `e8_assignment_finetune_ddp.py`, `e8_pretrain_ddp.py` | DDP 미세 튜닝 · 사전 학습 |
| `e8_baseline_tfidf.py` | TF-IDF 대조군 |
| `e8_norm_compare.py` | LayerNorm vs RMSNorm 사전 학습 비교 |
| `1208_LLM.ipynb` | Colab 실행 기록 (전체 텍스트 백본 · 80.2%) |
| `llmclassifierfinetune.ipynb` | Kaggle 실행 기록 (DDP · 과제 루프 탐색 · Light 백본 76.8%) |
| `e8_final_e7best_n24k.json`, `e8_tune_trials_e7best_n24k.csv` | 전체 텍스트 백본 결과 |
| `e8_final.json`, `e8_tune_best.json` | 과제 기본 크기 백본(128·2) 결과 |
| `e8_tune_trials_light.csv` | 학습 범위 · 손실 · lr 비교 (과제 기본 크기 백본, 리뷰 6천, 3 epoch) |
| `e8_baseline_tfidf.json`, `e8_norm_compare.json` | TF-IDF 대조군, LayerNorm vs RMSNorm 결과 |
| `e8_pretrain.json`, `e8_pretrain_run.md` | 맥 사전 학습(10만 자) 기록 |
| `make_e8_overview.py`, `make_e8_curve_compare.py`, `make_e8_data_flow.py` | 그림 |

```bash
S=experiments/e8_report
python $S/e8_tune_finetune.py pretrain --backbones e7best --lm-chars 0 \
  --max-steps 8000 --eval-every 100 --patience 10 --device cuda             # 전체 텍스트 백본
python $S/e8_tune_finetune.py tune --backbones e7best --unfreeze all --losses bce \
  --lrs 1e-3 3e-4 1e-4 --n-train 24000 --n-val 6000 --epochs 6 --batch-size 64 --device cuda
python $S/e8_tune_finetune.py final --seeds 0 1 2 --n-test 10000 --device cuda
python $S/e8_assignment_finetune.py tune --lrs 5e-5 1e-4 2e-4 --drop-rates 0.1 0.2 0.3 \
  --n-train 24000 --n-val 6000 --epochs 8 --monitor val_loss --patience 2 \
  --gpus-per-trial 1 --asha --out-dir /kaggle/working/e8                     # 과제 루프 탐색
python $S/e8_baseline_tfidf.py                                               # 대조군
python $S/e8_norm_compare.py                                                 # LayerNorm vs RMSNorm
```

Kaggle Python 3.13 + PyTorch 2.11에서는 Ray가 `__main__`의 함수를 직렬화하지 못한다(`cannot pickle 'GenericModule'`). 그래서 `e8_assignment_finetune.py`가 자기 자신을 모듈로 import해서 넘기도록 고쳤다.
