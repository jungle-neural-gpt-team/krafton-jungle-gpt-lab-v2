# e8_report 파일 안내

보고서: [e8_1_report.md](e8_1_report.md). 아래는 각 파일이 실험 흐름의 어디에 쓰였는지 정리한 표다.
가중치(`.pth`)는 `data/`에 있고 git에 올리지 않는다.

## 흐름

```
① 사전 학습 (백본 만들기)        ② 미세 튜닝 (분류)                    ③ 비교
e8_tune_finetune.py pretrain  →  e8_tune_finetune.py tune / final     e8_baseline_tfidf.py (TF-IDF)
e8_pretrain_ddp.py (DDP)         e8_assignment_finetune.py (과제 루프)  e8_norm_compare.py (RMSNorm)
                                 e8_assignment_finetune_ddp.py (DDP)
```

## ① 사전 학습

| 파일 | 하는 일 | 결과 · 보고서 위치 |
|:--|:--|:--|
| `e8_tune_finetune.py` (`pretrain`) | 384·8 백본을 사전 학습, val 최저 지점 저장. `--lm-chars 0`이면 텍스트 전체 | `data/e8_backbone_e7best.pth`, `e8_pretrain.json` · 보고서 "사전 학습 백본" |
| `e8_pretrain_run.md` | 맥에서 만든 10만 자 백본의 실행 조건 기록 (4.7365) | 보고서 "사전 학습 백본" |
| `e8_pretrain_ddp.py` | 같은 사전 학습을 GPU 2장 DDP로 (Kaggle) | `data/e8_backbone_e7best_ddp.pth` · 보고서 "사전 학습 백본" DDP 행 |

## ② 미세 튜닝

| 파일 | 하는 일 | 결과 · 보고서 위치 |
|:--|:--|:--|
| `e8_tune_finetune.py` (`tune`, `final`) | 백본 · 학습 범위 · 손실 · lr을 Ray Tune으로 탐색하고, 고른 설정을 시드 3개로 test | 아래 결과 파일들 |
| `e8_assignment_finetune.py` | 과제 루프(`train_classifier_simple`) + Ray Tune(lr × dropout) + 조기 종료 + W&B (Kaggle) | 보고서 "과제 루프 탐색" 표 (결과 파일은 Kaggle 출력에서 옮겨 적음) |
| `e8_assignment_finetune_ddp.py` | 미세 튜닝을 GPU 2장 DDP로 | 배선 확인만 |

| 결과 파일 | 어떤 실행 | 보고서 숫자 |
|:--|:--|:--|
| `e8_final_e7best_n24k.json`, `e8_tune_trials_e7best_n24k.csv`, `e8_tune_best_e7best_n24k.json` | 384·8 **Light-전체(사전 학습 파일 전부 138만 자)** 백본, 전체 학습 · BCE, 리뷰 2만 4천 (Colab) | **test 80.2%** |
| `e8_final.json`, `e8_tune_best.json`, `e8_tune_trials.csv` | 128·2 백본(10만 자), 전체 학습 · BCE, 리뷰 2만 4천 (맥) | test 76.9% |
| `e8_tune_trials_light.csv` | 128·2 백본, 학습 범위 × 손실 × lr, 리뷰 6천, 3 epoch (맥) | 출력층만 59 / 마지막 블록 62 / 전체 68 |

## ③ 비교

| 파일 | 하는 일 | 보고서 숫자 |
|:--|:--|:--|
| `e8_baseline_tfidf.py`, `e8_baseline_tfidf.json` | 글자 2~4gram TF-IDF + 로지스틱 회귀 (맥 CPU) | test 81.1% |
| `e8_norm_compare.py`, `e8_norm_compare.json` | LayerNorm vs RMSNorm 사전 학습 + 평균 성분 측정 (맥) | val 4.7447 vs 4.7442 |

## 그림 · 실행 기록

| 파일 | 내용 |
|:--|:--|
| `e8_overview.png` ← `make_e8_overview.py` | 보고서 맨 위 그림 (test 정확도, lr × dropout, 최적 조합 곡선) |
| `e8_curve_compare.png` ← `make_e8_curve_compare.py` | 두 백본의 epoch별 val loss · 정확도 |
| `e8_data_flow.png` ← `make_e8_data_flow.py` | 사전 학습 텍스트와 분류 데이터가 만들어지는 방식, 각 실험이 쓴 범위 |
| `e8_norm_compare.png` ← `e8_norm_compare.py` | LayerNorm vs RMSNorm |
| `1208_LLM.ipynb` | Colab 실행 기록: 사전 학습(10만 자 → 138만 자), 탐색, final 80.2% |
| `llmclassifierfinetune.ipynb` | Kaggle 실행 기록: 백본 재학습, DDP, 과제 루프 탐색, 재실행 76.8% |

## PR에 올리지 않은 파일 (로컬에만)

중간 탐색 결과와 옛 그림이다. 보고서에서 쓰지 않는다.
`e8_summary.png`, `e8_tune_curves.png`, `e8_chat.py`, `e8_classify.py`, `e8_*_light3ep.json`, `e8_*_e7best.json/csv`(리뷰 6천), `e8_*_light_ep10.*`, `e8_*_light_n24k.*`(위 `e8_tune_best.json`과 같은 내용), `e8_1_report_prev.md`, `colab/`
