# Day 7 복습 퀴즈 — 처음 답 vs 정정한 답

> ✅ 맞음 · △ 반쯤 맞음(보충) · ❌ 틀림 · 혼자 풀고 책·테스트로 확인

## Day 7 당일 퀴즈 — 4문항

### 1. `final_norm` 출력과 `out_head` logits

- `final_norm` 출력: `(B, T, C)`.
  - 각 토큰 벡터 `x_t`를 마지막 축 `C`에 대해 LayerNorm한 hidden state야.
  - `x_hat = (x - μ) / sqrt(σ² + ε)`, `y = γ x_hat + β` (γ, β는 `C` 크기).
  - shape은 바뀌지 않아. “출력 헤드에 넣기 전 정규화된 표현”을 표현해.
- `out_head`: `nn.Linear(C, V, bias=False)`.
  - 입력 `(B, T, C)` → 출력 `(B, T, V)`.
  - `logits = x W_out^T`, `W_out` shape은 `(V, C)`.
  - 각 위치 `t`의 `z_t = W_out h_t`(열 벡터 기준) 또는 `z_t = h_t W_out^T`(행 벡터 기준).
  - `z_v = <W_out[v], h_t>` — 각 어휘 토큰 방향에 대한 점수야.
  - `logits`는 확률이 아니라 softmax 전 점수야. 마지막 위치 logits는 “현재 시퀀스 다음 토큰” 예측이고, 모든 위치 logits는 각 위치의 다음 토큰 예측이야.
- loss용으로는 `(B,T,V) -> (B*T,V)`, target은 `(B,T) -> (B*T,)`로 펼쳐.

### 2. position index가 input과 같은 device여야 하는 이유

- 위치 인덱스는 `0..T-1`인 정수 텐서야.
  ```python
  pos_idx = torch.arange(T, device=in_idx.device, dtype=torch.long)
  ```
- `pos_emb` 가중치는 모델 파라미터라서 이미 `.to(DEVICE)`로 모델 디바이스에 있어.
- `pos_emb(pos_idx)`는 인덱스 텐서와 임베딩 가중치가 같은 device에 있어야 해. CPU 인덱스와 MPS/CUDA 가중치가 섞이면 device mismatch 에러가 나.
- dtype도 `torch.long`(정수)이어야 embedding lookup이 돼. float 인덱스는 안 돼.
- `forward` 안에서 `in_idx`를 옮기는 게 아니라, 학습 루프가 배치를 `.to(device)`로 옮겨. `forward`는 이미 디바이스에 있는 입력의 device를 보고 위치를 맞추는 거야.

### 3. 학습 전 loss가 `ln(vocab_size)` 근처인 이유

로짓이 모두 같아서 softmax가 균등 분포가 되면, 각 클래스 확률이 `1/V`야.

```text
p_v = 1/V
L = -log p_y = -log(1/V) = log(V)
```

- `V=300`이면 `ln(300) ≈ 5.704`, `V=200`이면 `ln(200) ≈ 5.298`.
- 랜덤 초기화 로짓이 정확히 같지는 않아서 초기 loss가 `5.75`나 `5.94`처럼 조금 다를 수 있어. 그래도 `ln(V)` 근처면 “아직 거의 균등한 상태에서 출발”한 거야.
- loss가 `ln(V)`보다 훨씬 크면 logits 스케일/초기화나 target 정렬을 의심하고, 훨씬 작으면 softmax를 미리 넣었는지 확인해.

### 4. tiny-batch overfit이 확인하는 것과 확인하지 못하는 것

아주 작은 배치(예: `(2,8)` 또는 한 배치)를 일부러 많이 학습해서 loss를 0에 가깝게 만드는 진단이야. 이 프로젝트 노트북의 “검증 2 — tiny-batch overfit”이 이 방식이야: `SMOKE_CONFIG` 모델, `xb = torch.randint(0, V, (2, 8))`, `yb = torch.randint(0, V, (2, 8))`, AdamW `lr=3e-3`, 200 step. 출력이 `5.8503 -> 0.0030`이면 “학습 루프가 실제로 loss를 줄였다”는 증거야.

확인하는 것:

- **연결:** forward → loss → backward → step이 연결돼서 loss가 실제로 줄어드는가.
- **gradient 흐름:** 각 파라미터에 `.grad`가 생기고, 학습 신호까지 도달하는가. 확인할 때는 `all(p.grad is not None for p in model.parameters() if p.requires_grad)`나 gradient norm을 봐.
- **loss/데이터 정렬:** 주어진 `(input, target)` 쌍에 대해 loss가 계산되는가. 단, “입력이 한 칸 밀린 다음 토큰인가”까지 자동으로 증명하진 않아. `input[:, 1:] == target[:, :-1]` 같은 별도 확인이 필요해.
- **capacity:** 그 작은 데이터를 외울 모델 용량/학습 설정이 되는가. loss가 0에 가까워지면 “외울 수는 있다”는 뜻이야.

확인하지 못하는 것:

- 새 데이터에서의 일반화
- 한국어/언어를 실제로 배우는지
- architecture, causal mask, position embedding, regularization, hyperparameter가 좋은지
- val loss도 좋아지는지
- “학습”이 아니라 “암기”인지

즉 tiny-batch overfit은 **파이프라인/그래프 연결 확인용**이고, 모델 품질 테스트가 아니야. `train_model_simple` 안에 자동으로 실행되는 함수는 아니고, 노트북의 별도 진단 셀에서 해. Smoke 학습(270 samples, 67 steps)은 실제 짧은 학습이고, tiny-batch overfit과는 다른 실험이야.

## 훈련 설정 숫자 (참고용)

| 설정 | batch_size | num_epochs | eval_freq | eval_iter |
|---|---:|---:|---:|---:|
| Smoke | 4 | 1 | 20 | 3 |
| Light | 8 | 5 | 100 | 5 |
| Basic | 16 | 2 | 200 | 10 |

오늘 퀴즈 파일에는 batch/epoch 숫자를 직접 묻는 문항은 아직 없어. 만약 “몇으로 했나”를 물으면 위 설정처럼 실험마다 다르다는 걸 같이 말하는 게 좋아.

## 1. 4.6 GPT 모델 구현하기

| # | 질문 | 내 답 | 정정한 답 |
|---|---|---|---|
| 1 | `GPTModel.forward`의 순서와 각 단계의 모양 ((2, 4) 입력 기준) | | |
| 2 | 파라미터를 세면 1억 6,300만인데 "1억 2,400만"이라 부르는 이유 (가중치 묶기) | | |
| 3 | 토큰 임베딩과 출력층이 같은 모양 (50257 × 768)인 이유 | | |
| 4 | 파라미터 1개 = float32 4바이트일 때 모델 메모리 계산 방법 | | |
| 5 | 블록 수·헤드 수·emb를 바꾸면 GPT-2 medium/large/XL이 되는데, 각 값은? | | |

## 2. 4.7 텍스트 생성하기

| # | 질문 | 내 답 | 정정한 답 |
|---|---|---|---|
| 1 | `generate_text_simple`의 반복 한 번: 로짓 → 무엇 → 무엇 → 이어 붙이기 | | |
| 2 | 로짓 중 **마지막 위치**만 쓰는 이유 | | |
| 3 | `idx[:, -context_size:]`로 자르는 이유 | | |
| 4 | argmax로 고르면 softmax를 해도 결과가 같은 이유 | | |
| 5 | 학습 안 한 모델의 생성 결과가 엉망인 이유 | | |

## 3. 5.1 생성 모델 평가하기 (손실)

| # | 질문 | 내 답 | 정정한 답 |
|---|---|---|---|
| 1 | 입력과 타깃은 어떻게 만드나? (한 칸 밀기) | | |
| 2 | 크로스 엔트로피 손실 = 정답 토큰 확률의 무엇? 계산 순서 | | |
| 3 | `cross_entropy`에 넣기 전에 로짓과 타깃을 `flatten`하는 이유와 모양 | | |
| 4 | 퍼플렉서티란? loss 5.3이면 퍼플렉서티는 약 얼마이고 무슨 뜻? | | |
| 5 | 학습 안 한 모델의 loss가 대략 ln(vocab)인 이유 (우리 Light는?) | | |

## 4. 5.2 LLM 훈련하기

| # | 질문 | 내 답 | 정정한 답 |
|---|---|---|---|
| 1 | 훈련 루프 한 스텝의 순서 (zero_grad, forward, loss, backward, step) | | |
| 2 | `optimizer.zero_grad()`를 안 하면? | | |
| 3 | `model.eval()` / `torch.no_grad()`를 평가 때 쓰는 이유 각각 | | |
| 4 | AdamW의 weight decay는 무엇을 막나? | | |
| 5 | train loss는 계속 내려가는데 val loss가 다시 오르면? (Day 5 실험 1-2 숫자와 연결) | | |

## 5. 5.4 가중치 저장·로드

| # | 질문 | 내 답 | 정정한 답 |
|---|---|---|---|
| 1 | `state_dict()`에는 무엇이 들어 있나? | | |
| 2 | 옵티마이저 상태까지 저장하는 이유 (AdamW가 기억하는 것) | | |
| 3 | 로드할 때 모델 구조가 같아야 하는 이유 | | |
| 4 | 로드 후 `model.eval()`을 하는 이유 | | |

---

## 보충: `in_idx`와 `N`/`V`의 의미

> 3-3의 `cross_entropy` flatten 질문 보충.

### `in_idx`는 위치 인덱스가 아니다

`in_idx`는 **입력 토큰 ID**야. 위치 인덱스는 모델 안의 `pos_idx`야.

```python
in_idx              # (B, T)  토큰 ID
tok_emb(in_idx)     # (B, T, C)

pos_idx = torch.arange(T)  # (T,)
pos_emb(pos_idx)           # (T, C)
```

`in_idx`는 토큰 임베딩 테이블에서 몇 번째 토큰 행을 가져올지 정하는 인덱스고, `pos_idx`는 몇 번째 위치인지 정하는 인덱스야.

### `F.cross_entropy`가 원하는 모양

```text
F.cross_entropy((N, C), (N,))
```

- `N`: 예측 위치 수 (클래스 수 아님)
- `C`: 한 위치에서 가능한 다음 토큰 클래스 수 = V

`(B, T, V)` logits와 `(B, T)` target은 이렇게 맞춰:

```python
logits.view(-1, logits.size(-1))  # (B*T, V)
target.view(-1)                  # (B*T,)
```

즉:

```text
(B, T, V) -> (B*T, V)
(B, T)    -> (B*T,)
N = B*T
C = V
```

### 작은 예시: B=2, T=3, V=4

```text
logits: (2, 3, 4) -> (6, 4)
target: (2, 3)    -> (6,)
```

| 행 | 위치 |
|---|---|
| 0 | b0, t0 |
| 1 | b0, t1 |
| 2 | b0, t2 |
| 3 | b1, t0 |
| 4 | b1, t1 |
| 5 | b1, t2 |

`N=6`은 위치 수, `C=4`는 위치마다의 클래스 수야. 각 행이 “한 위치의 다음 토큰 예측”이고, 그 행에 4개 클래스 점수가 있어. target은 그중 정답 클래스 ID 하나야.

### `N`과 `V`는 다르다

- `N` = 위치 수 = `B*T`
- `V` = 한 위치에서 가능한 클래스 수 = 어휘 크기

`(B,T,V)`를 `(B*T,V)`로 펴면 첫 축이 `B*T`, 둘째 축이 `V`야. `N=V`가 되려면 우연히 `B*T=V`여야 하고, 일반적인 경우는 아니야.

### `B*T*V` vs `B*T`

- 점수 스칼라 개수: `B*T*V`
- CE 항(다음 토큰 예측 위치) 개수: `B*T`
- loss 평균 나누는 수: `B*T`

모델은 위치마다 V개 클래스 점수를 출력하고, 손실은 그중 정답 클래스 확률만 꺼내서 `B*T`개 위치만큼 평균 내. `B*T*V`로 나누지 않아.

예: `B=2, T=4, V=50257`이면:

```text
logits: (2, 4, 50257) -> (8, 50257)
N = 8
C = 50257
점수 스칼라: 8 * 50257 = 402,056개
CE 항: 8개
loss = 8개 CE의 평균
```

한 줄 요약: **행은 위치, 열은 클래스.** `N`은 행 수, `V`는 열 수야.
