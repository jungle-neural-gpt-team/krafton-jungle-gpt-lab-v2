# Day 8 학습 로그

- 날짜: 2026-12-08
- 브랜치: `eungi-day8` (`b7f6ede`까지 push됨, 실험 문서 · 스크립트 일부는 아직 커밋 전)
- 교재: 6.1~6.3, 6.5~6.7 (분류 미세 튜닝)
- 과제 구현: `src/finetune.py`의 `prepare_for_classification`, `last_token_logits`

## 전체 흐름

사전 학습한 GPT의 "다음 토큰 예측기"를 "리뷰 감성 판정기"로 바꾸는 하루였어. 바뀌는 곳은 맨 끝(out_head)과, 어느 위치의 출력을 쓰느냐 두 군데뿐이야.

```mermaid
%%{init: {"themeVariables": {"fontSize": "22px"}, "flowchart": {"htmlLabels": true, "wrappingWidth": 400}}}%%
flowchart TD
    CKPT["사전 학습 백본<br/>out_head: 384 → 1000 (다음 토큰)"] --> PREP["prepare_for_classification<br/>전체 동결 → out_head를 384 → 2로 교체<br/>→ 마지막 블록 · final_norm 해제"]
    PREP --> IN["리뷰 token ID (B, T)<br/>오른쪽에 pad"]
    IN --> MODEL["model → logits (B, T, 2)"]
    MODEL --> LAST["last_token_logits<br/>리뷰마다 마지막 진짜 토큰 위치만<br/>→ (B, 2)"]
    LAST --> BR{"학습 / 예측"}
    BR -->|"학습"| CE["교차 엔트로피<br/>(B, 2) vs 정답 (B,)"]
    CE --> BWD["backward → AdamW step<br/>(requires_grad=True인 것만)"]
    BR -->|"예측"| ARG["argmax → 긍정 / 부정"]
```

### Day 1~8 전체 지도: 사전 학습 · 생성 · 미세 튜닝

Day 6·7 그림(몸통과 logits)에 Day 8의 미세 튜닝 갈래를 붙인 전체 그림이야. 몸통(임베딩 → 블록 8개 → final_norm)은 하나고, 끝에서 세 갈래로 나뉘어.

- **사전 학습:** out_head C → 1,000. 모든 위치(B·T개)에서 다음 토큰을 맞혀.
- **생성:** 같은 logits의 마지막 위치만 써서 토큰을 고르고 뒤에 붙여.
- **미세 튜닝:** out_head를 C → 2로 바꾸고, 리뷰마다 마지막 진짜 토큰 한 위치만 써.

```mermaid
%%{init: {"themeVariables": {"fontSize": "16px"}, "flowchart": {"htmlLabels": true, "wrappingWidth": 300, "nodeSpacing": 30, "rankSpacing": 40, "padding": 16}}}%%
flowchart TD
    TXT["리뷰 텍스트<br/>'이 영화 안 좋다'"] --> BPE["BPE encode<br/>UTF-8 바이트 → 병합 규칙 적용<br/>token ID 열"]

    BPE --> PRE["사전 학습 데이터 GPTDatasetV1<br/>이어 붙인 글을 128칸씩 자름<br/>input (B,T) · target = 한 칸 민 것 (B,T)"]
    BPE --> CLS["분류 데이터<br/>리뷰 하나 = 한 줄, 오른쪽에 pad<br/>input (B,T) · 정답 0/1 (B,)"]

    subgraph BODY["공통 몸통 GPTModel"]
        EMB["tok_emb[ID] + pos_emb[0..T-1]<br/>→ dropout · (B,T,C)"] --> BLK["TransformerBlock × 8<br/>h = x + Drop(MHA(LN₁(x)))<br/>y = h + Drop(FFN(LN₂(h)))<br/>(B,T,C)"]
        BLK --> FN["final_norm · (B,T,C)"]
    end

    PRE --> EMB
    CLS --> EMB

    FN --> LM["out_head: C → V<br/>logits (B,T,V)"]
    LM --> CEL["사전 학습: 모든 위치에서 다음 토큰 맞히기<br/>CE( (B·T,V), (B·T,) ) → loss 하나<br/>→ backward → AdamW"]
    LM --> GEN["생성: 마지막 위치 logits (B,V)<br/>→ argmax 또는 샘플링 → ID를 뒤에 붙임<br/>→ 반복 → decode"]

    FN --> CH["미세 튜닝: prepare_for_classification<br/>① 전체 동결 ② out_head를 C → 2로 교체<br/>③ 마지막 블록 · final_norm만 다시 학습 가능<br/>logits (B,T,2)"]
    CH --> LAST["last_token_logits<br/>last = (ID ≠ pad).sum(1) − 1, 0 아래면 0<br/>logits[arange(B), last] → (B,2)"]
    LAST --> CEC["학습: CE( (B,2), 정답 (B,) )<br/>→ backward (requires_grad인 것만)"]
    LAST --> PRED["예측: argmax → 긍정 / 부정"]

    classDef data fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef body fill:#DDEBFA,stroke:#356AC3,color:#173B73
    classDef lm fill:#F1EFE8,stroke:#5F5E5A,color:#444441
    classDef cls fill:#FFF3CD,stroke:#A87900,color:#624700
    class TXT,BPE,PRE,CLS data
    class EMB,BLK,FN body
    class LM,CEL,GEN lm
    class CH,LAST,CEC,PRED cls
```

## 1. 오늘 한 일

- `prepare_for_classification`: 전체 동결 → `out_head`를 `Linear(in_features, num_classes)`로 교체 → `trf_blocks[-1]`과 `final_norm` 해제.
  - 처음엔 `model.transformer_blocks[-1]`(속성 이름이 `trf_blocks`), `model.final_norm[-1]`(final_norm은 LayerNorm 하나라 인덱싱 불가)로 써서 틀렸다가 고쳤다.
- `last_token_logits`: 리뷰마다 마지막 진짜(non-pad) 토큰 위치의 logits만 꺼낸다.
  - 처음엔 `clamp` 결과를 `last_logits`에 넣어서 `test_all_pad_sample_uses_first_position`이 실패했다. `last`에 다시 넣도록 고쳤다.
- 사전 학습 백본(차원 384 · 블록 8)으로 미세 튜닝 실험: 과제 기본 설정, Ray Tune 탐색, TF-IDF 대조군.
- Kaggle(T4 × 2)에서 백본 재현, DDP 사전 학습, Ray Tune 미세 튜닝(lr × dropout).

내가 쓴 `last_token_logits`:

```python
logits = model(input_batch)                                  # (B, T, num_classes)
last = (input_batch != pad_token_id).sum(dim=1) - 1          # (B,) 마지막 진짜 토큰 위치
if (last < 0).any():
    last = torch.clamp(last, min=0)                          # 전부 pad인 샘플만 -1 → 0
last_logits = logits[torch.arange(logits.size(0)), last]     # (B, num_classes)
```

## 2. 개념 정리 (물어본 것들)

### 2.1 `requires_grad`, `.grad`, `in_features`

- `requires_grad=True`인 파라미터만 `backward()` 때 `.grad`가 채워지고, `optimizer.step()`은 `.grad`로 값을 바꿔. `False`로 두면 그 층은 "동결"이야.
- `in_features`는 Linear의 입력 차원. 기존 `out_head.in_features`(=emb_dim 384)를 그대로 써서 새 출력층을 만들면 차원을 하드코딩하지 않아도 돼.
- 새로 만든 `nn.Linear`는 기본이 `requires_grad=True`라 따로 풀 필요가 없어.

### 2.2 왜 "마지막 진짜 토큰"인가

- GPT는 causal이라 위치 t는 0..t만 봐. 문장 전체를 본 유일한 위치가 마지막 진짜 토큰이야.
- 교재의 `[:, -1, :]`는 뒤에 pad가 있으면 pad 자리를 읽어. 같은 리뷰도 pad 길이에 따라 결과가 달라져.
- **pad가 오른쪽에만 있다는 약속** 덕분에 "진짜 토큰 개수 − 1"이 마지막 위치가 돼. 왼쪽 pad였다면 이 공식은 틀리고, 오히려 `[:, -1, :]`가 맞는 방식이 돼.
- 전부 pad인 샘플은 진짜 토큰이 없어서 −1이 나와. −1은 파이썬에서 "맨 끝"이라 그대로 두면 pad를 읽으니까, 항상 같은 자리인 0으로 올려. 진짜 위치로 옮기는 게 아니라 빈 리뷰를 위한 자리 표시야.
- `logits[torch.arange(B), last]`는 두 목록을 같은 순서로 짝지어 칸을 골라: (0, last[0]), (1, last[1]), … 직접 확인한 예:
  `torch.arange(15).reshape(3, 5)[[0, 1, 2], [2, 4, 0]]` → `[2, 9, 10]`
- GPU/MPS에서는 `torch.arange(..., device=logits.device)`로 만들어야 장치 오류가 안 나.

### 2.3 out_head를 바꾸고 일부만 학습하는 이유

- 원래 out_head는 "어휘 1000개 중 다음 토큰" 점수. 분류는 "부정/긍정" 점수 2개가 필요해서 교체해. 교체하면 이 모델로는 더 이상 생성을 못 해.
- 아래쪽 블록은 일반적인 언어 정보(토큰 뜻, 문법)를 이미 배웠고, 라벨 데이터는 적어서 전체를 학습하면 과대적합 위험이 커. 그래서 위쪽(과제에 특화된 쪽)부터 풀어.
- 하지만 실제로 비교해 보니 우리 조건에서는 **전체 학습이 가장 좋았어** (과제 기본 백본, val 정확도: 출력층만 0.59 / 마지막 블록 0.62 / 전체 0.68).

### 2.4 사전 학습 loss vs 분류 loss

| | 사전 학습 | 감성 분류 |
|:--|:--|:--|
| 맞히는 것 | 다음 토큰 (클래스 1000개) | 긍정/부정 (클래스 2개) |
| 정답 | 입력을 한 칸 민 것 (라벨 불필요) | 사람이 붙인 라벨 |
| 쓰는 출력 | 모든 위치 (B, T, 1000) | 마지막 진짜 토큰 (B, 2) |

계산은 둘 다 교차 엔트로피(정답 확률에 −log, 평균)야. 다른 건 정답과 어느 위치를 쓰느냐뿐.

### 2.5 데이터: 사전 학습과 분류는 다른 파일

- 사전 학습: `nsmc_lm_train.txt` (리뷰 문장만, 라벨 없음). Light는 앞 10만 자만 써. 파일 전체(138만 자)의 약 7%야.
- 분류: `nsmc_sentiment_*.jsonl` (리뷰 + 라벨). train 13.8만 / val 1.2만 / test 5만(NSMC 공식 test).
- 사전 학습엔 test가 필요 없어. val은 조기 종료용이고, 사전 학습의 시험은 분류 test가 대신해.

### 2.6 예측은 argmax, 생성은 샘플링

- 생성은 여러 토큰을 이어 가야 해서 argmax만 쓰면 단조로워져. 그래서 temperature, top-k, top-p로 샘플링해.
- 분류는 답을 한 번 내고, 같은 리뷰엔 같은 답이 나와야 해서 argmax.
- 학습(loss) 때는 둘 다 안 써. 정답 확률로 교차 엔트로피를 계산해.
- top-p(nucleus): 확률 높은 순으로 더해서 합이 p를 넘을 때까지만 후보로 남겨. top-k는 후보 수가 고정, top-p는 모델의 확신 정도에 따라 후보 수가 바뀌어.

### 2.7 CE vs BCE, 로지스틱 회귀 vs 소프트맥스 회귀

- 클래스 2개면 CE(출력 2개)와 BCE(출력 1개)는 같은 식이야: softmax(z₀, z₁)의 긍정 확률 = sigmoid(z₁ − z₀).
- BCE + sigmoid = 로지스틱 회귀, CE + softmax = 소프트맥스 회귀(다항 로지스틱 회귀). K=2면 같아지고, CE 쪽에 쓰이지 않는 여분 가중치가 한 벌 있을 뿐.
- 실험 결과도 같은 lr에서 차이 0.01 안쪽. 과제 코드에 맞춰 CE를 쓰기로 했어.
- 차이가 커지는 건 확장할 때: 클래스 3개 이상 · 정답 하나 → CE, 정답 여러 개 동시(다중 라벨) → BCE.
- PyTorch: `F.cross_entropy`(logits와 정수 정답), `F.binary_cross_entropy_with_logits`(logits와 실수 0/1). softmax/sigmoid를 미리 씌워 넣으면 두 번 적용돼서 틀려.
- 정확도는 계단 함수라 기울기가 0. 그래서 학습에는 교차 엔트로피를 써.

### 2.8 Adam vs SGD, 그리고 AdamW

- SGD: 모든 가중치에 lr 하나. Adam: 기울기 평균(m)과 제곱 평균(v)을 기억해서 가중치마다 보폭을 자동 조절. 메모리는 약 3배.
- 트랜스포머는 가중치 종류마다 기울기 크기가 크게 달라서 Adam 계열이 표준.
- AdamW는 weight decay를 √v로 나누지 않고 따로 적용해서 규제가 의도대로 작동해. 과제는 사전 학습 · 미세 튜닝 모두 AdamW.
- 백본 파일엔 가중치만 있고 옵티마이저 상태는 없어. 미세 튜닝은 새 AdamW로 시작하니까, 미세 튜닝 설정을 바꿔도 사전 학습을 다시 할 필요는 없어.

### 2.9 LayerNorm vs RMSNorm

| | LayerNorm | RMSNorm |
|:--|:--|:--|
| 식 | scale × (x − 평균) / √(분산 + ε) + shift | scale × x / √(평균(x²) + ε) |
| 평균 빼기 | 있음 | 없음 |
| 파라미터 | scale, shift | scale만 |

- [1, 2, 3]과 [11, 12, 13]은 LayerNorm을 거치면 같은 값이 되지만, RMSNorm은 평균 정보가 남아서 달라.
- 최근 LLM(Llama, Qwen, Mistral, DeepSeek, Gemma 등)은 대부분 RMSNorm을 써. 성능은 비슷하고, 계산이 더 단순하고, 파라미터가 절반이라서.
- 우리 블록은 pre-LN이라 숏컷으로는 x가 정규화 없이 그대로 더해지고, 정규화는 가지(어텐션 · FFN) 입력에만 들어가. 그래서 "숏컷이 쌓아 온 평균을 가지가 지운 채로 봐야 하나"가 RMSNorm 실험의 질문이야. 비교 스크립트: `experiments/e8_report/e8_norm_compare.py`.

### 2.10 DDP vs Ray Tune vs FSDP

| | Ray Tune | DDP | FSDP |
|:--|:--|:--|:--|
| 목적 | 여러 설정 비교 | 모델 하나를 빨리 | 한 장에 안 들어가는 모델 |
| GPU마다 | 다른 조합 전체 | 같은 모델 복사본, 배치 나눔 | 모델 조각(1/N) |
| 통신 | 없음 | 매 step 기울기 합치기 | 매 층 조각 모으기 + 기울기 나누기 |

- 우리 모델(1,500만 파라미터, 가중치+기울기+AdamW 상태 약 240MB)은 T4 한 장에 충분히 들어가서 FSDP는 필요 없어.
- 조합 여러 개를 비교할 땐 Ray Tune(GPU마다 다른 조합)이 DDP보다 전체 시간이 짧아. 통신이 없으니까.

### 2.11 GPU를 꽉 쓰려면: 배치, lr, 워밍업, AMP

- GPU당 배치를 키우면 GPU를 더 채우지만, epoch당 step이 줄고 작은 배치의 "흔들림"(약한 규제)이 사라져. lr도 다시 맞춰야 해.
- 학습률 워밍업: 처음 몇백 step 동안 lr을 0에서 목표값까지 천천히 올려. 큰 lr에서 초반 발산을 막아 (교재 부록 D.1).
- AMP(혼합 정밀도): 계산을 fp16으로 해서 T4 텐서 코어로 1.5~3배 빠르고 메모리 절반. `GradScaler`로 작은 기울기가 0이 되는 걸 막아.
- Light(시퀀스 641개)에서 배치 64면 epoch당 10 step이라 손해야. 큰 배치는 데이터가 많을 때 의미 있어.

### 2.12 미세 튜닝에서 적당한 epoch 수를 정하는 것

- 데이터 양, lr, 학습 범위(전체일수록 빨리 과대적합), 규제(dropout · weight decay), 배치, 백본 품질.
- **무엇을 기준으로 고르나**도 중요해. 이전 탐색에서 val loss 최저는 2 epoch, val 정확도 최고는 5 epoch이었어. 그래서 `--monitor val_loss`로 기준을 명시했어.
- epoch을 Ray 축으로 두지 않은 이유: 8 epoch짜리 한 번이 3 · 5 epoch 상태를 이미 지나가. epoch마다 재면서 조기 종료가 고르게 하는 게 더 싸.

## 3. 실험

### 3.1 사전 학습 백본 (Light 10만 자, 384 · 8 · 4)

Day 7 결과(블록은 8쯤, 차원은 384~512에서 멈춤, 헤드는 4 ≈ 16)로 크기를 골랐어. 과제 코드 + 조기 종료.

| 실행 | best val (step) | 멈춘 step | 총 시간 |
|:--|--:|--:|--:|
| 맥 MPS | 4.7365 (475) | 625 | – |
| Colab GPU 1장 | 4.7405 (400) | 550 | 35.8초 (65ms/step) |
| Kaggle DDP 2장 (GPU당 배치 4) | 4.7440 (475) | 625 | 36.0초 (58ms/step) |

- 세 결과 차이 최대 0.0075 < 시드 흔들림 0.012. DDP로 나눠도 같은 학습이야.
- DDP 이득은 step당 약 1.1배. GPU당 일이 너무 작아서 통신 비용이 이득을 상쇄했어.
- 과제 기본 크기(128 · 2)는 4.8815 (1500 step까지 내려가는 중).

### 3.2 분류: 지금까지의 test 정확도 (1만 개)

| 설정 | 분류 train | test |
|:--|--:|--:|
| 과제 기본 (384 · 8 백본, 마지막 블록만, CE, lr 5e-4, 5 epoch) | 4,000 | 0.650 |
| 과제 기본 백본(128 · 2), 전체 학습, BCE, lr 1e-3, 3 epoch | 6,000 | 0.681 |
| 전체 텍스트(138만 자) 백본 384 · 8, 전체 학습, BCE, 클리핑, lr 1e-4 (Colab) | 24,000 | 0.802 |
| 같은 설정, Light(10만 자) 백본 (Kaggle) | 24,000 | 0.768 |
| TF-IDF 글자 2~4gram + 로지스틱 회귀 (대조군) | 6,000 | 0.811 |

- 과제 기본 설정은 val loss가 2 epoch 이후 계속 올랐어(0.622 → 0.835). 조기 종료가 필요한 이유.
- TF-IDF는 "사전 학습 없이 단어 조각 빈도만으로" 얼마나 되는지 보는 기준선이야. 분류기는 같은 로지스틱 회귀이고 특징만 달라. Light 백본으로는 77% 근처에서 막혔는데, Colab 노트북을 다시 보니 80.2% 실행은 **리뷰 텍스트 전체(138만 자)로 사전 학습한 백본**을 썼어. 같은 미세 튜닝 설정에서 사전 학습 텍스트만 14배로 늘리자 76.8 → 80.2. "사전 학습 데이터가 병목" 가설이 맞았어.

### 3.3 Kaggle Ray Tune: lr × dropout (진행 중)

`e8_assignment_finetune.py` (과제 루프 + Ray Tune + 조기 종료 + W&B), 백본 384 · 8, 전체 학습, CE, 리뷰 2만 4천 / val 6천, 배치 64, 최대 8 epoch, val loss 2 epoch 연속 악화 시 종료, ASHA.

2 epoch 시점 val loss (중간 관찰):

| lr \ dropout | 0.1 | 0.2 | 0.3 |
|:--|--:|--:|--:|
| 5e-5 | (5 epoch까지 감) | 0.531 | 0.560 |
| 1e-4 | 0.521 | 0.547 | 0.561 |
| 2e-4 | (4 epoch까지 감) | 0.516 | 진행 중 |

- 같은 lr에서 dropout이 클수록 2 epoch 시점 val loss가 높았어. 초반에는 dropout이 학습을 늦춰.
- 최적 조합: lr 2e-4 · dropout 0.2, val loss 0.496 (4 epoch), val 정확도 76.2%. 9개 모두 바닥 0.50~0.56이라 lr · dropout은 바닥 높이를 거의 못 바꿨어.
- 같은 Light 백본에 Colab 80.2% 설정(BCE · 클리핑)을 그대로 쓰니 test 76.8% → 차이는 클리핑 · BCE가 아니라 백본(사전 학습 텍스트 양)이었어.
- LayerNorm vs RMSNorm: 사전 학습 val 4.7447 vs 4.7442로 같음. 정규화 층 입력의 평균 성분이 0.3% 이하라 평균 빼기가 하는 일이 거의 없었어.

## 4. 막혔던 것과 해결

- **Kaggle 인터넷:** `kernelSessions.enableInternet denied` → 전화번호 인증 후 Settings에서 Internet On.
- **예약 실행에 GPU 불가:** Schedule 창 취소하고 셀을 직접 실행.
- **업로드가 20분 넘게 안 끝남:** 백본(60MB)을 빼고 9MB zip으로 올린 뒤, Kaggle에서 백본을 다시 사전 학습(2~4분).
- **Ray가 학습 함수를 못 보냄:** `cannot pickle 'GenericModule'`. 스크립트로 실행하면 함수가 `__main__` 소속이라 torch 모듈까지 직렬화하려다 실패. 같은 파일을 모듈로 import해서 넘기도록 패치.
- **메모리:** 이 스크립트는 리뷰를 128까지 pad해서 배치 64면 메모리를 많이 써. T4 한 장에 조합 2개 대신 1개(`--gpus-per-trial 1`).
- **W&B 키:** 코드에 쓰지 않고 Kaggle Secrets(`WANDB_API_KEY`)에 넣음.

## 5. 과제와 다르게 한 것

TODO 함수, 손실(CE), 학습 루프(`train_classifier_simple`)는 과제 그대로. 다른 건 실험 설정과 도구야.

- 사전 학습: 크기 384 · 8(과제 128 · 2), 조기 종료 + 최저 지점 저장(과제는 5 epoch, 마지막 저장), val 전체 평가.
- 미세 튜닝: 전체 학습(과제는 마지막 블록만), 리뷰 2만 4천(과제 4천), lr · dropout 탐색, 배치 64(과제 16), 최대 8 epoch + 조기 종료, 정확도를 전체 데이터로 측정, 공식 test로 최종 평가.
- 없는 것: 미세 튜닝의 그레이디언트 클리핑 · 워밍업 · lr 감쇠 (과제 루프에도 없음).
- 과제 기본 설정 결과(0.650)를 따로 남겨서 "과제 설정 → 추가 실험" 순서로 보고.

## 6. AI 사용 기록 (REPORT.md "참고와 AI 사용"에 옮길 것)

- 개념 설명: requires_grad, in_features, 마지막 토큰을 쓰는 이유, clamp, advanced indexing, CE/BCE, 로지스틱 · 소프트맥스 회귀, Adam/SGD, LayerNorm/RMSNorm, DDP/Ray/FSDP, 워밍업/AMP.
- 오류 해석: `last_token_logits` 테스트 실패(clamp 결과를 잘못된 변수에 넣음), Ray 직렬화 오류, Kaggle 권한 오류.
- TODO 함수는 직접 구현. `prepare_for_classification` 수정본을 AI가 한 번 통째로 준 적이 있는데, 붙여 넣지 않고 두 오류(`trf_blocks`, `final_norm`)를 직접 고침.
- 실험 스크립트는 AI가 작성: `e8_tune_finetune.py`, `e8_assignment_finetune.py`, `e8_assignment_finetune_ddp.py`, `e8_pretrain_ddp.py`, `e8_norm_compare.py`, Kaggle 패치.
- 받은 설명은 작은 tensor로 확인함 (예: `torch.arange(15).reshape(3, 5)[[0, 1, 2], [2, 4, 0]]`).

## 7. 남은 것

- [x] Ray Tune 최종 표 → 가장자리인지, dropout에 따라 best epoch이 밀리는지 확인
- [ ] final: 최적 조합 · 시드 3개 · test 1만 개 → TF-IDF 0.811과 비교
- [ ] 결과 파일 내려받아 `e8_1_report.md`에 4.5절로 추가, 그림 1장
- [x] (선택) `e8_norm_compare.py`로 LayerNorm vs RMSNorm (맥, 10분)
- [ ] REPORT.md 4장 · AI 사용 기록, 커밋 · PR (`kaggle_e8*.zip`, `wandb/` 제외)
