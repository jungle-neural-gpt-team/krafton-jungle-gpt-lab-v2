# 실험 폴더 안내

이 폴더에는 GPT를 밑바닥부터 만들면서 한 실험이 **주제별로** 들어 있습니다. 주제 폴더는 모델이 만들어지는 순서(토큰 → 어텐션 → 트랜스포머 블록 → 사전 학습 → 미세 튜닝 → 생성)대로 번호를 붙였습니다.

- 주제 폴더 바로 아래에 실험 코드(`.py`)가 있습니다.
- `plots/`에는 그래프(`.png`)만 있습니다.
- `results/`에는 실험마다 저장한 숫자 결과(`.json`, `.txt`), 학습 기록(`.log`), 숫자 요약(`summary.txt`)이 있습니다.
- `common/`에는 여러 실험이 함께 쓰는 코드가 있습니다.
- 모든 명령은 **레포 폴더에서** 실행합니다. 예: `python experiments/2_attention/sqrt_dk_scaling.py`
- 모델 가중치(`.pt`), token 캐시, Basic 단어장(`data/nsmc_bpe_vocab_basic.json`)은 커밋하지 않았습니다.

```
experiments/
  common/                여러 실험이 같이 쓰는 코드
  1_tokenizer_data/      단어장 크기, max_length, stride, emb_dim, batch, 데이터로더
  2_attention/           √d_k로 나누기, 드롭아웃, 헤드 수, head_dim
  3_transformer_block/   층 정규화, 숏컷 연결, GELU vs ReLU, 피드 포워드, 블록 안 순서
  4_pretraining/         GPT 사전 학습 실험(Light·Basic), 사전 학습 모델 개선, 문장 생성
  5_finetuning/          감성 분류 미세 튜닝: 학습 범위, 사전 학습 효과, 분류 위치, 하이퍼파라미터, 오답 분석, 분류 데모
  6_decoding/            생성 설정: temperature, top-k
```

---

## common/ — 같이 쓰는 코드
| 파일 | 내용 | 쓰는 곳 |
|---|---|---|
| `small_gpt_variants.py` | Light 데이터, 부품(층 정규화, 숏컷, 활성화 함수, 피드 포워드, 순서)을 바꿀 수 있는 블록과 작은 GPT, 학습 루프 | 3_transformer_block |
| `pretrain_common.py` | 사전 학습용 token 캐시, 모델 만들기, 학습 루프, 결과 저장 (`PRETRAIN_RES` 환경 변수로 결과 폴더 지정) | 4_pretraining, 5_finetuning, 6_decoding |
| `finetune_common.py` | 감성 데이터 token 캐시, 파운데이션 모델 경로, 미세 튜닝 데이터로더 (`FINETUNE_RES` 환경 변수로 결과 폴더 지정) | 5_finetuning, 6_decoding |

## 1_tokenizer_data/ — 토큰과 데이터
| 코드 | 확인한 것 | 그래프 |
|---|---|---|
| `vocab_size.py` | 단어장 300개(Smoke) vs 1,000개(Light): 리뷰 하나당 token 수, context 안에 들어가는 리뷰 비율, 단어장 학습 시간 | `plots/vocab_size.png` |
| `max_length.py` | max_length 32/64/128/256: 리뷰가 통째로 들어가는 비율, 학습 샘플 수 | `plots/max_length.png` |
| `stride.py` | stride를 줄여 샘플을 겹치게 자르면: 샘플 수, 중복, 타깃이 보는 문맥 길이 | `plots/stride.png` |
| `embedding_dim.py` | emb_dim 64/128/192: 임베딩·출력층 파라미터와 메모리 | `plots/embedding_dim.png` |
| `batch_size.py` | batch 8/16/32/64: epoch당 step 수, 메모리, 처리 속도 | `plots/batch_size.png` |
| `dataloader_exercise.py` | 교재 연습문제 2.2: max_length와 stride에 따라 데이터로더가 만드는 (입력, 타깃) | 출력만 |

## 2_attention/ — 어텐션
| 코드 | 확인한 것 | 그래프 / 결과 |
|---|---|---|
| `sqrt_dk_scaling.py` | 점수를 √d_k로 나누지 않으면 softmax가 한 token에 몰리고, 점수 칸의 기울기가 0이 되는가 | `plots/sqrt_dk_scaling.png` |
| `dropout_toy.py` | 작은 신경망에서 드롭아웃 0 vs 0.3: 과적합을 실제로 막는가 | `plots/dropout_toy.png` |
| `num_heads_toy.py` | "앞 숫자 4개 맞히기"에서 헤드 1·2·4개 비교 (파라미터 수 같음) | `plots/num_heads_toy.png` |
| `head_dim_toy.py` | 같은 문제에서 헤드를 16개까지 늘리면(head_dim 1) 계속 좋아지는가 | `plots/head_dim_toy.png`, `results/head_dim_toy.txt` |
| `head_dim_pick.py` | head_dim이 작으면 쿼리가 1등으로 만들 수 없는 키가 생기는가 | `plots/head_dim_pick.png`, `results/head_dim_pick.txt` |

## 3_transformer_block/ — 트랜스포머 블록의 부품
| 코드 | 확인한 것 | 그래프 |
|---|---|---|
| `layernorm_base.py` | 기본 학습률에서 층 정규화 사전 / 사후 / 없음, 블록 2·8·16개 | `plots/layernorm_b_std_after.png`, `layernorm_d_grad_first.png`, `layernorm_f_loss_depth.png` |
| `layernorm.py` | 큰 학습률(0.003, 0.01)에서 같은 비교: 기울기 폭주와 소실 | `plots/layernorm_a_std.png`, `layernorm_c_attn.png`, `layernorm_e_grad_train.png`, `layernorm_g_loss_lr.png` |
| `shortcut.py` | 숏컷 연결이 없으면 입력 쪽 기울기가 사라지는가 (교재 그림 4-12 재현 포함) | `plots/shortcut_a_book.png` ~ `shortcut_d_loss.png` |
| `gelu_vs_relu.py` | ReLU를 쓰면 기울기가 0인 칸(죽은 칸)이 생기는가 | `plots/gelu_relu_a_dead.png` ~ `gelu_relu_c_loss.png` |
| `feedforward.py` | 피드 포워드를 빼면 (파라미터 수를 맞춰도) 나빠지는가 | `plots/feedforward_loss.png` |
| `block_order.py` | 블록 안 순서를 피드 포워드 → 어텐션으로 바꾸면 | `plots/block_order_loss.png` |
| `unigram_plateau.py` | 망가진 모델(숏컷 없음, 큰 학습률의 사후 층 정규화)이 val loss 6.29에서 멈추는 이유: token 비율만 아는 유니그램 모델과 비교 | `plots/unigram_plateau_curves.png`, `unigram_plateau_next_token.png` |

숫자 결과는 `results/<코드 이름>.txt`에 있습니다.

## 4_pretraining/ — GPT 사전 학습
| 코드 | 하는 일 |
|---|---|
| `run_light.py` | Light 설정(어휘 1,000개, 블록 2개)으로 사전 학습 실험을 6개씩 동시에 돌림 (`python experiments/4_pretraining/run_light.py phase1` → `phase2`) |
| `run_basic_colab.py` | 같은 실험을 Basic 설정(어휘 3,000개, 블록 4개)으로 Colab GPU에서 돌림 (`prep` → `run`, `PRETRAIN_RES`를 드라이브 폴더로) |
| `improve_foundation.py` | 실험에서 좋았던 방향(emb 288, 학습률 1e-3, 오래 학습, 드롭아웃)을 합쳐 사전 학습 모델 개선 (`run A drop=0.4 epochs=30`), 문장 생성 (`gen A_drop0.4_epochs30 "문장"`) |
| `generate.py` | Basic 기준 모델로 문장 이어 쓰기 |
| `attention_heads.py` | 최종 파운데이션 모델의 헤드를 하나씩: 학습 전후로 어디를 보는지(바로 앞 token, 지금 리뷰 안, 가장 진한 칸, 평균 거리) → `plots/basic/attention_heads_*.png` |
| `plot_scales.py` | 과제 규모별(Smoke, Light, Basic)과 최종 파운데이션 모델의 loss 곡선 한 장 (Smoke는 과제 설정 그대로 다시 학습, 약 2초) → `plots/scale_loss_curves.png`, `results/scale_summary.txt` (REPORT.md 4절) |
| `plot_light.py`, `plot_basic.py`, `plot_improve.py` | 그래프 → `plots/light/`, `plots/basic/`, 숫자 요약 → `results/light/summary.txt`, `results/basic/summary.txt`, `results/basic/improve_summary.txt` |

`plots/light/`와 `plots/basic/`에는 같은 이름의 그래프가 있습니다: `seed`(seed 흔들림), `epochs`(과적합), `context_length`, `stride`, `emb_dim`, `batch_size`, `dropout_small_data`, `dropout_rate`, `causal_mask`, `num_heads`, `resume_optimizer_state`(옵티마이저 상태 저장), `weight_tying`(가중치 묶기), `learning_rate`, `adamw_vs_sgd`. `plots/basic/`에는 `light_vs_basic`, `light_vs_basic_effects`, `improve_curves`, `improve_lr`(사전 학습 모델 개선), `attention_heads_scores`, `attention_heads_examples`(헤드별 어텐션)도 있습니다. 파운데이션 모델이 이어 쓴 문장 예시는 `results/basic/generate_samples.txt`에 있습니다.

결과는 `results/light/`, `results/basic/`에 있습니다. 개선한 파운데이션 모델 가중치는 `results/basic/best_A_drop0.4_epochs30.pt`에 두어야 미세 튜닝과 생성 실험이 돌아갑니다(커밋하지 않음).

## 5_finetuning/ — 감성 분류 미세 튜닝
| 코드 | 하는 일 |
|---|---|
| `run.py` | 실험 하나: `python experiments/5_finetuning/run.py 이름 seed 바꿀값=값 ...` (`scope` head/last/last2/full/blkK(K번째 블록 하나만, 0부터), `init` pre/random, `pool` valid/book, `n_train`, `lr`, `wd`, `batch`, `epochs`, `drop`, `save`, `eval_every`). GPU가 있으면(Colab) GPU에서 학습 |
| `run_all.py` | 기본 실험(학습 범위, 사전 학습 vs 무작위 시작, 교재 방식, Basic 기준 모델) 한 번에 |
| `search_hparams.py` | 하이퍼파라미터 탐색 1단계(`1`: 학습 범위 × 학습률), 2단계(`2`: dropout, batch, weight decay, 블록 수) |
| `pad_length_test.py` | 교재 `[:, -1, :]`와 마지막 실제 token 방식을 pad 길이만 바꿔 평가 |
| `grad_and_weight_change.py` | 학습 범위별 층마다의 gradient와 가중치 변화 |
| `error_analysis.py` | 리뷰 특징별 정확도, 확신을 갖고 틀린 리뷰 (`error_analysis.py full_s1`) |
| `layer_probe.py` | 층별 선형 탐침: 층마다 마지막 실제 token 벡터로 로지스틱 회귀를 학습해 감성이 얼마나 드러나는지 잼 (무작위, 사전 학습, 마지막 블록 학습, 전체 학습) → `plots/layer_probe.png` |
| `block_scope.py` | 블록 하나만(+ final_norm + head) 학습했을 때 어느 블록이 가장 도움이 되나 + 층별 탐침 → `plots/block_scope.png`, `results/block_scope.txt` |
| `plot_data_size.py` | 감성 학습 리뷰 수(1만, 3만, 6만, 137,996개)별 정확도 (Colab T4에서 학습) → `plots/data_size.png`, `results/data_size.txt` |
| `classify.py` | 분류 데모: `python experiments/5_finetuning/classify.py data_n137996_s2 "리뷰"` (최종 모델, 리뷰 137,996개로 학습) (리뷰를 빼면 한 줄씩 입력) |
| `status.py` | 돌고 있는 실험의 진행 상황 |
| `plot.py` | 그래프 → `plots/`, 숫자 요약 → `results/summary.txt` |

## 6_decoding/ — 생성 설정
| 코드 | 하는 일 |
|---|---|
| `temperature_topk.py` | temperature와 top-k에 따른 다음 token 확률, 실제 후보 수, 생성 문장의 다양성(distinct-2)과 그럴듯함(NLL). `plot`을 붙이면 생성은 건너뛰고 그래프만 다시 그림 |

그래프: `plots/next_token_bars.png`, `temperature_top1.png`, `topk_candidates.png`, `diversity_vs_nll.png` / 결과: `results/decoding.json`
