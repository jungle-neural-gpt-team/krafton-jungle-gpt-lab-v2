# Day 7 학습 로그

- 날짜: 2026-12-07
- 브랜치: `eungi-day7` (`f98cb6a`), 기준: `3222980` (로컬 `eungi-day6`)
- 문서/PR 브랜치: `eungi-day7-docs` (`3c49da8`)
- 상태: 모델 작업 커밋 후 clean (이 학습 로그는 새로 추가), `origin/eungi-day7`과 동일, `tests/test_model.py` 21 passed

## 전체 흐름 (logits view)

이 그림이 이 로그의 전체 지도야. `logits`는 `(B,T,V)` 점수를 만들고, 학습은 CE로 스칼라 loss, 생성은 마지막 위치만 `(B,V)`로 내려서 토큰을 골라 다시 붙여.

```mermaid
%%{init: {"themeVariables": {"fontSize": "24px"}, "flowchart": {"htmlLabels": true, "wrappingWidth": 400, "nodeSpacing": 40, "rankSpacing": 50, "padding": 20}}}%%
flowchart TD
    IN["in_idx (B,T)"] --> EMB["tok_emb + pos_emb<br/>(B,T,C)"]
    EMB --> DROP["drop_emb<br/>(B,T,C)"]
    DROP --> BLOCKS["trf_blocks<br/>(B,T,C)"]
    BLOCKS --> NORM["final_norm<br/>(B,T,C)"]
    NORM --> HEAD["out_head<br/>logits (B,T,V)"]
    HEAD --> BRANCH{"학습 / 생성"}
    BRANCH -->|"학습"| CE["F.cross_entropy<br/>(B*T,V) vs (B*T,)<br/>→ scalar loss"]
    CE --> BWD["backward()<br/>→ optimizer.step()"]
    BRANCH -->|"생성"| LAST["logits[:, -1, :]<br/>(B,V)"]
    LAST --> SOFT["top_k / temperature?<br/>probs (B,V)"]
    SOFT --> PICK["argmax / multinomial<br/>(B,1)"]
    PICK --> APPEND["torch.cat dim=1<br/>(B,T+1)"]
    APPEND -->|"반복"| LAST
    APPEND -->|"끝/EOS"| DECODE["tokenizer.decode<br/>텍스트"]
```

## 1. 오늘 한 일

- `src/model.py`에 남아 있던 `GPTModel.forward`와 `generate_text_simple`을 구현했다.
- `GPTModel.forward`: token ID `(B, T)` → token embedding + position embedding → dropout → transformer blocks → final norm → output head → logits `(B, T, vocab_size)`.
- `generate_text_simple`: greedy decoding. `idx`의 뒤쪽 `context_size`개만 잘라서 모델에 넣고, 마지막 위치의 logits에서 argmax로 다음 토큰을 골라 이어 붙인다.
- `tests/test_model.py` 21개 통과.

커밋: `f98cb6a feat: GPTModel.forward와 generate_text_simple 구현`
`eungi-day7`은 이미 day6 작업(`3222980`) 위에 만든 day7 브랜치라서, 새 브랜치를 또 만들 필요는 없었다. 이 커밋은 `origin/eungi-day7`에 올라가 있다.

## 2. `in_idx`가 뭐야?

`in_idx`는 특별한 함수가 아니라, **모델 입력으로 들어가는 token ID 행렬**이야. 보통 모양은 `(B, T)`야.

- `B` = batch size (한 번에 보는 문장 수)
- `T` = sequence length (한 문장의 토큰 수)
- 각 값이 `0 ~ vocab_size-1` 사이의 토큰 ID이고, dtype은 보통 `torch.long`이야.

`GPTModel.forward`에서 일어나는 일은 이거야.

```python
batch_size, seq_len = in_idx.shape          # (B, T)에서 T만 사용
tok_emb = self.tok_emb(in_idx)              # (B, T, C): 토큰 ID를 임베딩 벡터로
pos_idx = torch.arange(seq_len, device=in_idx.device)  # (T,)
pos_emb = self.pos_emb(pos_idx)             # (T, C): 위치 임베딩
x = self.drop_emb(tok_emb + pos_emb)        # (B, T, C): 토큰 + 위치
x = self.trf_blocks(x)                      # (B, T, C): 트랜스포머 블록 통과
x = self.final_norm(x)                      # (B, T, C)
logits = self.out_head(x)                   # (B, T, vocab_size): 다음 토큰 점수
return logits
```

핵심은 `in_idx`가 "입력 인덱스"라기보다 **입력 토큰 ID**라는 뜻이야. 모델 안에서 위치를 나타내는 `pos_idx`와는 달라. `in_idx`는 "무엇이 입력인지"를 담는 텐서고, `pos_idx`는 "몇 번째 위치인지"를 만드는 텐서야.

`generate_text_simple`도 같은 흐름이야.

```python
idx_cond = idx[:, -context_size:]           # (B, context_size): 문맥 창만 잘라서
logits = model(idx_cond)                    # (B, context_size, vocab_size)
last_logits = logits[:, -1, :]              # (B, vocab_size): 마지막 위치만
next_token = torch.argmax(last_logits, dim=-1, keepdim=True)  # (B, 1)
idx = torch.cat((idx, next_token), dim=1)   # (B, T+1)
```

`idx_cond`는 문맥이 `context_length`보다 길어지지 않게 뒤에서 잘라 주는 거야. `last_logits`는 다음 토큰을 예측하는 위치고, `argmax`는 가장 점수 높은 토큰 하나를 고르는 greedy 방식이야. temperature/top-k는 나중에 `train.py`의 `generate()`에서 붙인다고 주석에 적혀 있어.

## 3. 내가 물어본 것 다섯 가지

### 1) 작은 차원에서는 헤드 많을수록, 큰 차원에서는 헤드 1이 좋은 이유

헤드당 차원이 `d/H`라서, 작은 차원에서는 헤드를 늘려도 각 헤드의 용량보다 **서로 다른 관계를 맡는 헤드의 수**가 병목이 되기 쉬워. 큰 차원에서는 헤드 하나가 이미 충분히 넓은데, 16으로 나누면 헤드당 48차원으로 줄어 전체 차원을 보는 어텐션이 안 되기 쉬워. 그래서 작은 쪽은 헤드 많을수록, 큰 쪽은 헤드 1이 유리해. 이 실험은 교차점(256~384)만 보여줄 뿐, 용량/최적화/과적합 중 주원인은 분리하지 않았어.

### 2) 잔차가 헤드 수가 많을 때의 불리함을 줄이는 이유

잔차는 원래 토큰 임베딩을 어텐션 출력에 더해서, 어텐션이 약해도 토큰 정보가 남게 해. 768에서 헤드 16은 헤드당 48차원이라, 잔차가 없으면 좁은 헤드의 손실이 그대로 남는 구조야. 실제로 768에서 헤드 16은 `6.750 → 6.138`(0.612 좋아짐), 헤드 1은 `5.431 → 5.343`(0.088 좋아짐)이야. 잔차가 헤드 16 쪽 손해를 더 많이 깎은 거지. 다만 잔차만(`5.345 → 5.359`, 폭 −0.014)과 LN+잔차(`5.343 → 6.138`, 폭 −0.795)가 달라서 pre-LN과의 상호작용은 더 봐야 해. 단일 시드라서 "항상 그렇다"고 단정하긴 이르다.

### 3) 앞 문맥이 덜 쌓였을 때의 불리함

첫 위치(`0번`)에는 앞 토큰이 없어서 어텐션이 볼 게 없어. 잔차가 없으면 그 위치에서 어텐션 출력만 받아 토큰 정보를 잃을 수 있는데, 잔차가 있으면 원래 임베딩이 남아서 정보가 살아남아. 그래서 첫 위치 손해가 LN만 `-0.76` → 잔차만 `-0.11` → 잔차+LN `-0.07`로 줄어. 다만 3시드 평균이 아직 `-0.07`이라 "이득이 된다"까지는 아니고 "손해가 줄어든다"까지야. `0~9번 평균 +0.153`(시드 0)은 다른 집계라서 `0번 단독 -0.07`과 섞으면 안 돼.

### 4) Smoke/Light/Basic의 블록 수

지금은 블록 1개 기준이라 직접적인 답은 없어. 블록이 늘면 어텐션+FFN+잔차/LN 스택이 하나 더해져서 깊이·수용 영역·용량이 커지지만, 파라미터/시간도 늘고 작은 데이터에서는 과적합 위험이 커져. Smoke는 1블록이 무난할 가능성이 크고, Light는 1~2, Basic은 2~4 정도가 후보지만 이건 데이터가 아니라 추정이야. 예전에 블록 2층으로 돌린 건 "어텐션을 빼도 성능이 같은가"를 본 것이지 블록 수 스윕은 아니었어. 정하려면 같은 조건에서 1/2/3블록을 돌려 val과 val−train을 비교해야 해.

### 5) FFN이 헤드 수 효과를 상쇄하는 이유

FFN은 토큰별 비선형 변환이라 위치 간 혼합은 안 하지만, 토큰별 표현력을 크게 늘려. FFN이 강하면 모델이 헤드 하나의 어텐션 혼합에 덜 의존하고 FFN 쪽에서도 많은 일을 할 수 있어서, 헤드 수를 늘렸을 때 추가로 얻는 게 줄어들어. Light의 userblock이 헤드 `0/1/4/16`에서 `4.94–4.96`으로 거의 평평한 게 그 신호야. Smoke에서는 반대로 헤드 1이 가장 좋고 헤드 0이 가장 높아서, FFN이 작은 데이터의 어텐션 문제를 해결하지는 못해. 즉 FFN이 헤드 수 효과를 "지운다"기보다, 헤드 수와 무관한 토큰별 계산의 비중을 키워서 헤드 수 민감도를 낮추는 쪽으로 보는 게 맞아.

## 4. 아직 열린 것 / 다음 실험

- 블록 수 스윕: 같은 Light 조건에서 1/2/3블록을 돌려 `val`과 `val−train` 비교. 지금은 1블록 기준이라 추정만 있음.
- 768·헤드16·잔차만: `5.345 → 5.359`(폭 −0.014)로 거의 사라짐. 보고서 C 행과 PR 본문에 반영됨.
- `src/model.py`의 남은 stub 2개는 `f98cb6a`에서 구현됨. 모델 테스트 21개 통과.
- 보고서/PR 브랜치 `eungi-day7-docs`(`3c49da8`)는 별도. 필요하면 나중에 `eungi-day7`에 merge.

## 4.5 드롭아웃 위치와 블록 수 실험 설계

- 현재 `src/model.py`의 드롭아웃 위치: `drop_emb`(토큰+위치 임베딩 후), attention 내부 `dropout=cfg["drop_rate"]`, `drop_shortcut`(어텐션/FFN 잔차 경로 전). FFN에는 드롭아웃이 없어.
- 깊이 실험에서는 드롭아웃을 고정하는 게 중요해. 기존 1블록 결과가 `drop_rate=0.1`이니, 1/2/3블록 비교는 0.1로 고정해. 깊이만 보고 싶으면 0.0으로 고정한 별도 세트를 하나 더 돌려. 드롭아웃 위치를 깊이마다 바꾸면 어떤 효과인지 가릴 수 없어.
- FFN 드롭아웃을 추가하려면 `FeedForward` 안(또는 FFN 출력 후)에 별도 `drop_ffn`으로 넣고, 이것도 모든 블록 수에서 같은 값으로 고정. 위치(어텐션/FFN/잔차)와 깊이를 동시에 바꾸지 말고 2단계로 나눠.
- 블록 수: Light, `emb_dim=128`, `n_heads=16`(또는 8) 고정, `drop_rate=0.1` 고정, 1,500 steps, seeds 0/1/2, `n_layers=1/2/3`(필요하면 4). `UserBlockGPT`에 `n_layers`를 추가해 블록을 쌓고, `CondMHA`처럼 어텐션만 있는 모델로 대체하면 안 돼(FFN이 빠진 조건임).
- 지표: final val, best val, final train, val−train, params, sec/step. 1→2는 좋아지고 2→3은 완만/포화, 3+는 과적합으로 val 상승 가능. 다만 이건 가설이고, 지금 데이터에는 1블록만 있어.

## 4.6 블록 반복의 의미와 실험 순서

- `n_layers=2`는 같은 블록 타입을 두 번 쌓는 거야. 블록 1의 출력이 블록 2의 입력이 되고, 각 블록은 자기 attention/FFN 가중치를 따로 가져. 같은 가중치를 재사용하는 게 아니라 같은 구조를 반복하는 거야. `GPTModel`은 `nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])`로 만들고, `UserBlockGPT`는 현재 `n_layers=1`로 하드코딩돼 있어.
- 블록을 늘리면 토큰 표현은 더 깊게 비선형 변환을 거치지만, 문맥 길이(`context_length`)나 헤드 수가 늘어나는 건 아니야. 파라미터/시간/과적합 위험은 늘어나.
- 시간이 없으면 3D 완전 요인설계(`차원 × 헤드 × 블록`)보다 단계식이 좋아. 기존 89/90 격자는 1블록이니까, 먼저 Light에서 좋은 dim/head 하나를 고정하고 1/2/3블록을 돌려. 그다음 그 결과(2가 좋으면 2, 3이 좋으면 3)를 기준으로 dim×head를 일부만 다시 확인하는 식이야. 전체 3D는 run 수가 너무 많고, 상호작용이 큰지 먼저 보는 게 좋아.
- 드롭아웃은 현재 `drop_emb`, attention 내부, `drop_shortcut`(어텐션/FFN 잔차 전)에 있고 FFN에는 없어. 깊이 실험에서는 드롭아웃을 고정하고(0.1 또는 0.0), 위치를 바꾸려면 별도 조건으로 분리해. FFN 드롭아웃은 나중에 별도 조건으로.

## 4.7 1블록 기준 최적 헤드 (Light, A=LN+잔차)

- 64:16 `5.7216`, 128:16 `5.1695`, 256:16 `4.9766`, 384:1 `5.0145`, 512:1 `5.1152`, 768:1 `5.3432`
- 전체 최고: 256/16 A `4.9766`
- 블록 실험 추천: 256/16에서 1/2/3블록을 먼저. 그다음 768/1과 64/16에서 best block만 재확인. 6차원×3블록은 18 run/seed라 1 seed로 먼저 보고, 좋은 2~3차원만 3 seed로 늘리는 게 시간상 나아.
- early stopping은 모든 블록에 같은 규칙/같은 patience로 적용해야 비교가 공정해. 지금은 fixed 1,500 steps + best/final val을 같이 보는 방식이 안전해.

## 4.8 출력층/로짓/소프트맥스

- 흐름: 임베딩 → 블록들 → `final_norm` → `out_head` → logits.
- `out_head` 입력은 `(B,T,C)`, `nn.Linear(C,V,bias=False)`의 가중치는 `(V,C)`. 계산은 `(B,T,C) @ (C,V) = (B,T,V)`. 위치별 독립적인 선형변환이고, T를 섞지는 않아.
- `bias=False`는 `logits = xW^T`라는 뜻. bias가 있으면 `+b`(V,)가 모든 위치에 더해짐. 최종 LayerNorm의 shift와 역할이 일부 겹쳐서 생략하는 GPT 구현이 많아. 필수는 아니고 설계 선택이야.
- logits는 확률 전 점수. 학습 손실은 cross-entropy. `F.cross_entropy`는 `(N,V)`와 `(N,)`을 기대하므로 `(B,T,V)`를 `(B*T,V)`로, target을 `(B*T,)`로 펼쳐. 내부적으로 log-softmax를 적용해 `-log p_target`을 계산해. loss에 softmax를 미리 넣으면 안 돼.
- 생성: `probs = softmax(logits, dim=-1)`. 마지막 위치 `logits[:, -1, :]`에서 greedy는 `argmax`, 샘플링은 `multinomial`. temperature는 `logits / T`, top-k/top-p는 후보 제한. `argmax(softmax(z)) = argmax(z)`라서 greedy는 softmax 전에도 같은 결과야.
- 최종 norm 전 드롭아웃: 현재 코드에는 없어. 드롭아웃은 임베딩 후, attention 내부, 각 sublayer 출력 후 residual add 전에 있어. "다음 블록 전"처럼 보이는 건 residual add 전 드롭아웃이 다음 블록 입력에 영향을 주기 때문이야. 최종 norm 직전에 드롭아웃을 넣는 건 별개의 설계 선택이고, 블록 수 실험에서는 현재 구조를 고정하는 게 좋아.

## 4.9 블록 실험 세팅과 부분 결과

- 스크립트: `experiments/e6_report/e6_block_grid.py`
- 세팅: Light, `dim=256`, `heads=16`, `layers=1/2/3`, `drop=0.1`, 1,500 steps, eval 100, val 25 batch, seeds 0/1/2, AdamW lr 3e-4, weight decay 0.1, grad clip 1.0, batch 8.
- `BlockGPT`는 기존 `UserBlockGPT`와 같은 블록 구조를 `ModuleList`로 쌓은 거야. 1블록 기준이 기존 userblock과 같은 구조야.
- 실행: `/opt/anaconda3/envs/gpt-lab/bin/python experiments/e6_report/e6_block_grid.py`
- 분리 설계: 1블록은 E5의 d256/d384 h0/h16 3seed를 쓰고, 2/3블록은 `256/384 × h0/h16 × L2/L3`을 1 seed로 돌려 3×3 표를 만든다. 이러면 층 효과는 head/dim 안에서, head/dim 효과는 층 1에서 따로 본다.
- 새 run: 6개 셀을 새로 돌렸고 d256 h16 L3은 기존 결과를 썼어(d256 h0 L2/L3, d384 h0 L2/L3, d384 h16 L2/L3).
- 256/16 3블록 결과: L1 s0 final 4.9982 / best 4.8590. L2는 3 seed mean final 5.1714 / best 4.8208 (s0 5.1736/4.8172, s1 5.1706/4.8316, s2 5.1698/4.8137). L3는 mean final 5.2771 / best 4.8072 (s0 5.2948/4.8114, s1 5.2676/4.8056, s2 5.2689/4.8046). 층이 늘면 final은 나빠지고 best는 조금 좋아지는 쪽이야.
- 분리 결과(최종 기준, 괄호는 best):

| cell | L1 final (best) | L2 final (best) | L3 final (best) |
|---|---:|---:|---:|
| d256 h0 | 4.863 (4.817) | 4.894 (4.781) | 4.966 (4.768) |
| d256 h16 | 5.012 (4.872) | 5.171 (4.821) | 5.277 (4.807) |
| d384 h0 | 5.020 (4.789) | 5.188 (4.765) | 5.404 (4.764) |
| d384 h16 | 5.389 (4.847) | 5.804 (4.794) | 6.062 (4.791) |

- final은 L1→L3에서 모든 셀에서 나빠져(+0.10 d256/h0, +0.27 d256/h16, +0.38 d384/h0, +0.67 d384/h16). best는 반대로 조금 좋아져(−0.02~−0.06). 즉 블록 효과는 final에서는 dim/head에 따라 커지고, best에서는 거의 일정해.
- 헤드/차원 효과는 층이 늘수록 벌어져: L3에서 h0 vs h16은 d256 0.31, d384 0.66; d256 vs d384는 h0 0.44, h16 0.79. 더 깊은 모델에서 헤드16/큰 차원의 페널티가 커져.
- L1은 E5 3 seed, L2/L3는 1 seed(256 h16만 3 seed)야. 8개 셀 모두 방향은 일관되지만 1 seed 셀은 노이즈가 있어.

## 5. 오늘 더 공부할 것

- `in_idx`, `pos_idx`, `idx_cond`, `last_logits`, `next_token`의 모양과 왜 그렇게 자르는지 다시 확인.
- `generate_text_simple`의 greedy와 `train.py`의 `generate()`(temperature/top-k) 차이.
- 블록 수 스윕 결과를 넣으면 이 로그에 이어서 업데이트.

---

## 6. logits → loss → generation 전체 흐름

Day 6의 "한눈에 보기" HEAD 그림에서 이어지는 학습/생성 흐름이야. 학습은 target과 loss로 역전파하고, 생성은 마지막 위치 logits에서 다음 토큰을 골라 이어 붙여.

Day 6의 `HEAD`까지가 순전풀이야. 그 아래는 두 갈래로 갈라져.

1. **학습:** logits를 정답 next-token과 비교해 cross-entropy loss를 만들고, backward로 모든 가중치를 업데이트한다.
2. **생성:** 마지막 위치의 logits에서 다음 토큰 하나를 고르고, 그 토큰을 입력 뒤에 붙여 다시 넣는다. 반복한 뒤 `tokenizer.decode`로 텍스트를 만든다.

#### 1) target은 input을 한 칸 민 것

`GPTDatasetV1`은 슬라이딩 윈도에서 target을 한 칸 뒤로 민다.

```text
token_ids = [t0, t1, t2, t3]
start 0, max_length 3:
  input  = [t0, t1, t2]
  target = [t1, t2, t3]
```

- 위치 0의 입력 `t0` → 목표 `t1`
- 위치 1의 입력 `t1` → 목표 `t2`
- 위치 2의 입력 `t2` → 목표 `t3`

그래서 첫 토큰 `t0`는 입력일 뿐 target이 아니고, 마지막 target `t3`는 입력 창의 바로 다음 토큰이야. `calc_loss_batch`는 이 `(input_batch, target_batch)`를 받아 모든 위치의 CE를 평균낸다.

```python
# src/dataset.py
input_seq = token_ids[start:start + max_length]
target_seq = token_ids[start + 1:start + max_length + 1]

# src/train.py
logits = model(input_batch)  # (B, T, vocab_size)
loss = torch.nn.functional.cross_entropy(
    logits.view(-1, logits.size(-1)),
    target_batch.view(-1),
)
```

이 줄이 하는 일을 풀어보면:

- `logits`는 `(B,T,V)`야. `logits.size(-1)`는 마지막 축의 크기, 즉 어휘 크기 `V`야.
- `logits.view(-1, V)`는 `(B,T,V)`를 `(B*T,V)`로 펴. 위치 하나가 행 하나가 돼. 예를 들어 `B=2, T=3, V=4`면 `(2,3,4)` → `(6,4)`.
- `target_batch`는 `(B,T)`이고, `target_batch.view(-1)`은 `(B*T,)`로 펴. 각 행의 정답 토큰 ID가 하나씩 대응해.
- `F.cross_entropy`는 각 행에 대해 `softmax(logits)`의 정답 확률 `p_y`를 구해 `-log p_y`를 계산하고, `B*T`개 값을 평균해. 즉 `(B*T,V)`와 `(B*T,)`를 받아 스칼라 loss 하나를 돌려줘.
- 이 줄은 모델 출력을 바꾸지 않아. 모양만 맞추고 loss만 계산해. target을 한 칸 미는 일은 `GPTDatasetV1`이 이미 해.
- `logits`는 확률이 아니라 점수(logit) 그대로 넘겨. `F.cross_entropy`가 내부에서 log-softmax를 적용해. `softmax`를 먼저 넣으면 안 돼.
- `reduction='mean'`이 기본이라 `B*T`로 평균해. 합으로 쓰고 싶으면 `reduction='sum'`, 패딩 위치를 빼려면 `ignore_index`를 쓰면 돼. 지금 데이터 로더는 패딩을 쓰지 않아.

`logits`는 위치마다 독립이다. 위치 `t`의 `logits[b,t,:]`는 “`t`까지 보고 `t+1`을 맞히는 점수”야. 그래서 loss는 마지막 한 위치가 아니라 `B*T`개 위치 모두에 대해 계산하고 평균한다. 학습 중에는 정답 접두사를 입력하는 teacher forcing이고, 생성은 모델이 자기 예측을 입력하는 free-running이다.

마지막 위치만 쓰는 분류 문제와 헷갈리기 쉬운데, 인과 LM은 기본적으로 모든 위치의 다음 토큰을 맞히는 게 목표야. 마지막 위치만 쓰려면 `logits[:, -1, :]`와 target 하나만 쓰면 되지만, 그 경우엔 시퀀스 전체의 문맥 학습을 놓친다. 생성은 마지막 위치만 쓰고, 학습은 모든 위치를 쓴다.

#### 2) logits → loss → gradient

`logits (B,T,V)`는 softmax 전 점수야. 확률도, 정답과의 비교도 아직 안 한 상태고, `F.cross_entropy`가 내부적으로 log-softmax를 적용해 `-log p_target`을 계산한다.

```text
p_i = softmax(z_i)
L = -(1/N) * sum_i log p_i[y_i]
  = -(1/N) * sum_i [ z_{i,y_i} - logsumexp(z_i) ]
```

- `N = B*T` (위치 수 × 배치 크기)
- `y_i`는 위치 `i`의 정답 토큰 ID
- `z_{i,y_i}`는 정답 토큰의 logit

이 loss를 줄이면 `p_y`가 커진다. `log`는 단조증가라서 `-log p_y`를 최소화하는 것과 `p_y`를 최대화하는 것이 같아. gradient는 logits에 대해 이렇게 간단해.

```text
∂L/∂z_i = (p_i - onehot(y_i)) / N
```

정답 토큰은 `p_y - 1`(음수), 나머지는 `p_v`(양수)라서 gradient descent가 정답 logit을 올리고 나머지 logit을 내린다. out head가 `logits = h W_out^T`이므로, 정답 토큰 행 `W_out[y]`와 마지막 hidden `h`의 내적이 정답 logit이야. loss는 그 행을 `h`와 더 정렬시키고, 앞쪽 레이어는 `h`가 그 행과 더 잘 맞도록 조정된다. 최종 norm은 out head 바로 앞에서 hidden을 정규화하고, out head는 C→V 선형변환이야. `bias=False`라 `logits = h W_out^T`고, bias가 있으면 `+b`가 모든 위치에 더해진다.

**중요:** loss에는 softmax를 미리 넣지 않는다. `F.cross_entropy(logits, target)`에 logits를 그대로 넘긴다. `softmax`를 먼저 넣으면 확률을 다시 log-softmax하는 꼴이라 틀려. 확률은 생성/해석할 때 따로 만든다.

**학습과 생성의 차이:** 학습은 target이 이미 있어서 loss로 비교하고, 생성은 target이 없어서 모델이 고른 토큰을 다시 입력으로 넣는다. “정답과 비교”는 학습 단계 이야기야. 생성은 그 다음 토큰을 맞히는 게 아니라, 현재 분포에서 하나를 골라 이어 붙인다.

#### 3) softmax → argmax/sampling → append → decode

생성에서는 마지막 위치의 logits만 쓴다.

```python
idx_cond = idx[:, -context_size:]       # (B, context_size)
logits = model(idx_cond)                # (B, context_size, V)
last_logits = logits[:, -1, :]          # (B, V): 다음 토큰 예측
next_token = torch.argmax(last_logits, dim=-1, keepdim=True)  # (B, 1)
idx = torch.cat((idx, next_token), dim=1)
```

- `probs = softmax(logits, dim=-1)`이면 `p_v = exp(z_v) / Σ_u exp(z_u)`.
- greedy는 `argmax(z) = argmax(p)`. softmax는 단조라 순서를 바꾸지 않아. 그래서 greedy는 logits에서 바로 argmax해도 돼.
- 샘플링은 `multinomial(p, 1)`로 확률에서 뽑는다. temperature는 `z / T`, top-k/top-p는 후보를 제한한 뒤 softmax/sample.
- 고른 토큰 ID를 `idx` 뒤에 붙이고, 최대 길이/종료 토큰까지 반복한다. 마지막에 `tokenizer.decode(idx)`로 텍스트를 만든다. 모델은 텍스트를 직접 내놓는 게 아니라 토큰 ID 열을 내놓고, 디코딩이 텍스트로 바꾼다.

`train.py`의 `generate`는 temperature=0이면 greedy, `temperature>0`이면 softmax 후 multinomial, `top_k`가 있으면 상위 k만 남긴다. `generate_text_simple`은 greedy만 지원한다. 생성은 매 스텝 전체 문맥을 다시 넣는 단순 구현이고, 실제로는 KV cache로 줄일 수 있어.

```mermaid
%%{init: {"themeVariables": {"fontSize": "24px"}, "flowchart": {"htmlLabels": true, "wrappingWidth": 400, "nodeSpacing": 40, "rankSpacing": 50, "padding": 20}}}%%
flowchart LR
    TOK["token_ids<br/>[t0,t1,t2,t3]"] --> IN["input<br/>[t0,t1,t2]"]
    TOK --> TGT["target<br/>[t1,t2,t3]"]
    IN --> MODEL["model(input)<br/>logits (B,T,V)"]
    TGT --> LOSS["cross-entropy<br/>0→t1, 1→t2, 2→t3"]
    MODEL --> LOSS
```

```mermaid
%%{init: {"themeVariables": {"fontSize": "24px"}, "flowchart": {"htmlLabels": true, "wrappingWidth": 400, "nodeSpacing": 45, "rankSpacing": 55, "padding": 24}}}%%
flowchart TD
    HEAD["Day 6 한눈에 보기의 HEAD<br/>logits (B,T,V)"] --> BRANCH{"학습?"}
    BRANCH -->|"학습"| LOSS["cross-entropy<br/>L = -log p_target"]
    LOSS --> BACK["backward()<br/>dL/dlogits = (p - onehot)/N"]
    BACK --> STEP["optimizer.step()<br/>정답 logit ↑, 나머지 ↓"]
    BRANCH -->|"생성"| SOFT["softmax(logits, dim=-1)<br/>p (B,T,V)"]
    SOFT --> LAST["마지막 위치만<br/>logits (B,V)"]
    LAST --> RULE{"선택 규칙"}
    RULE -->|"greedy"| ARG["argmax(logits)<br/>= argmax(p)"]
    RULE -->|"sampling"| SAMPLE["multinomial(p)<br/>temperature/top-k/top-p"]
    ARG --> APPEND["다음 토큰 ID append"]
    SAMPLE --> APPEND
    APPEND --> DONE{"끝?"}
    DONE -->|"아니오"| HEAD
    DONE -->|"예"| DECODE["tokenizer.decode<br/>→ 텍스트"]
```

#### 4) dropout 위치

Day 6 로그의 “이 프로젝트의 Dropout 위치” 정리와 같은 내용이야. 정리하면:

- `drop_emb`: `tok_emb + pos_emb` 바로 뒤, 블록 전. 임베딩과 위치 임베딩의 합을 드롭아웃.
- `MultiHeadAttention.dropout`: softmax를 만든 attention weights에 적용. `scaled_dot_product_attention` 안에서 `weights_for_sum = dropout(attn_weights)` 후 `weights_for_sum @ values`. 반환하는 `attn_weights`는 dropout 적용 전 값이야. Day 6 블록 그림의 `Z = Dropout(A) V`가 이거야.
- `TransformerBlock.drop_shortcut`: attention 출력과 FFN 출력을 각각 residual add 직전에 드롭아웃. `x + drop_shortcut(att_out)`, `x + drop_shortcut(ff_out)`. 같은 모듈이지만 호출할 때마다 새 마스크가 나와. residual로 더해지는 원래 `x`/`h` 경로는 드롭아웃되지 않아.
- FFN 안, `final_norm` 뒤, `out_head` 안에는 dropout이 없어. `FeedForward`는 Linear→GELU→Linear뿐이야.

`model.train()`일 때만 dropout이 켜지고, `model.eval()`이면 identity야. `evaluate_model`과 `generate_and_print_sample`은 eval로 바꿨다가 train으로 되돌린다. `generate_text_simple` 자체는 eval을 호출하지 않으니, 직접 쓸 때는 호출 전에 `model.eval()`을 켜야 해. 학습 후 생성에 dropout이 남으면 결과가 조금 달라질 수 있어.

#### 5) cross-entropy 말고 다른 방법

| 방법 | target/비교 | 이 과제에서 |
|---|---|---|
| CE / NLL | one-hot next token | 기본. `F.cross_entropy` = log-softmax + NLL |
| KL divergence | soft target/teacher | distillation, soft label. one-hot이면 CE와 같고, soft target이면 엔트로피만큼 차이 |
| MSE | probability/logit | 가능하지만 비표준. 확률 스케일/그래디언트가 다름 |
| focal loss | CE에 hard-example 가중치 | 클래스 불균형이 클 때. 다음 토큰 예측 기본은 아님 |
| label smoothing | softened one-hot | calibration/일반화 목적. target이 one-hot이 아니게 됨 |
| contrastive/InfoNCE | positive/negative pair | retrieval/representation, 다음 토큰 CE와 다른 과제 |
| RLHF/선호 손실 | 사람 선호 비교 | 사전학습이 아니라 후학습 |

정확도(accuracy)는 loss가 아니라 지표야. loss는 “정답에 얼마나 낮은 확률을 줬나”를 벌하고, accuracy는 “argmax가 맞았나”를 세. 학습이 진행되면 둘 다 좋아지는 게 보통이지만, loss는 확률 차이를, accuracy는 맞/틀만 보기 때문에 따로 봐야 해.

이 프로젝트에서는 next-token prediction의 기본 손실인 CE/NLL을 쓰는 게 맞아. 다른 방법은 “무엇을 맞추고 싶은지”가 바뀔 때 써: teacher/soft target이면 KL, hard-example을 더 보고 싶으면 focal, 확률 보정이 목표면 label smoothing 같은 식이야.

## 7. generate의 `T0`, `context_size`, `min(T0, context_size)`

- `T0`: 생성 전 `idx`의 토큰 수. `(B,T0)`.
- `T`: 현재 `idx`의 길이. 토큰을 하나 붙이면 `T+1`.
- `context_size`: 모델이 한 번의 forward pass에서 보는 최대 문맥 길이. 모델의 `context_length`와 같은 값.
- `idx[:, -context_size:]`의 실제 길이는 `min(T0, context_size)`야.
  - `T0 <= context_size`: 프롬프트 전체가 들어가서 `T0`.
  - `T0 > context_size`: 마지막 `context_size`만 잘려서 `context_size`.
- 여기서 `min`은 텐서 연산이 아니라 “두 값 중 실제 길이”를 설명하는 말이야. 코드에서는 `min(...)`을 명시적으로 쓰지 않아도 슬라이싱이 그렇게 동작해. `(B, min(T0, context_size))`는 모양 주석이야.
- 생성 중에는 매 스텝 모델 입력 길이가 `min(현재 길이, context_size)`야. 최종 `idx` 길이는 `T0 + max_new_tokens`일 수 있지만, 모델은 항상 마지막 `context_size`만 봐.
- `generate_text_simple`은 EOS 중단이 없어서 최종 `(B, T0 + max_new_tokens)`. `train.py.generate`는 EOS에서 멈출 수 있어.

| 값 | 의미 | shape |
|---|---|---|
| `idx` | 생성 전 프롬프트 | `(B,T0)` |
| `idx_cond` | 모델에 넣는 최근 문맥 | `(B, min(T0,context_size))` |
| 모델 출력 | 모든 위치의 logits | `(B, min(T0,context_size), V)` |
| 마지막 logits/probs | 다음 토큰 분포 | `(B,V)` |
| `idx_next` | 고른 토큰 ID | `(B,1)` |
| append 후 `idx` | ID 열 하나 증가 | `(B,T+1)` |
| 최종 `generate_text_simple` | EOS 없음 | `(B,T0+max_new_tokens)` |

한 줄: `T0`는 시작 길이, `T`는 지금 길이, `context_size`는 모델이 보는 최대 창이야. 슬라이싱은 “뒤에서 context_size개”인데, 창보다 프롬프트가 짧으면 전부 가져와. 그래서 실제 길이는 둘 중 작은 쪽인 `min(T0, context_size)`야.

## 8. logits view 수식

### 1) 블록 출력과 최종 norm

- 토큰 임베딩 + 위치 임베딩: `(B,T,C)`
- `x = trf_blocks(x)`: `(B,T,C)` — residual stream
- `x = final_norm(x)`: `(B,T,C)` — 각 토큰 벡터를 마지막 축 C에 대해 정규화
- `logits = out_head(x)`: `(B,T,V)` — C에서 V로

블록 내부에는 `norm1`/`norm2`와 residual add가 있지만, `final_norm`은 모든 블록을 지난 뒤 한 번 더 적용되는 별도 층이야. 책의 `logits = W_out r^T + b_out`에서 `r`은 이 최종 hidden state(정규화 후)를 뜻해. 코드에서 이미 `final_norm`을 거친 `x`를 `out_head`에 넣으므로 `logits = x W_out^T` (이 저장소는 `bias=False`)야.

### 2) out_head: C에서 V로

`out_head = nn.Linear(C, V, bias=False)`이므로 `logits = x W_out^T`야.

- `x`: `(B,T,C)`, `W_out`: `(V,C)`, `W_out^T`: `(C,V)`
- `logits`: `(B,T,V)`
- 한 토큰만 보면 `z = W_out x_t` (열 벡터 기준) 또는 `z = x_t W_out^T` (행 벡터 기준). 성분으로는 `z_v = sum_c W_out[v,c] x_{t,c}`.
- `z_v`는 hidden `x_t`와 `W_out`의 `v`번째 행 `W_out[v]`의 내적이야. 즉 각 어휘 토큰에 대응하는 방향을 hidden 공간에서 채점하는 선형층이야.
- bias가 있으면 `z = W_out x_t + b_out`, `b_out` shape은 `(V,)`야. 이 저장소는 `bias=False`라 `b_out`이 없어.
- `W_out^T`의 `T`는 transpose야. 거듭제곱이 아니야. 시간 index로 쓰면 `z_t = W_out x_t^T + b_out`처럼 쓸 수 있어.

### 3) softmax

`p_k = exp(z_k) / sum_j exp(z_j)`, `sum_k p_k = 1`.

- `p` shape은 `(B,T,V)`야. 각 위치의 마지막 축만 정규화해.
- 수치 안정성을 위해 `m = max_k z_k`를 빼고 계산해도 결과가 같아: `p_k = exp(z_k - m) / sum_j exp(z_j - m)`.
- `logits`는 확률이 아니라 점수야. softmax는 생성/해석할 때 확률을 만들 때 써.

### 4) cross-entropy

`L_t = -log p_t[y_t] = logsumexp(z_t) - z_t[y_t]`.

`L = (1/N) * sum_t L_t`, `N = B*T`.

- `logits.view(-1,V)`는 `(B*T,V)`로 펴는 거야. `V`를 없애지 않아.
- `target.view(-1)`은 `(B*T,)`야. 각 행에 정답 클래스 인덱스 하나가 있어.
- CE는 각 행을 독립 분류 문제로 보고 정답 로그 확률의 음의 평균을 구해. 위치 `t`와 배치 `b`가 모두 하나의 학습 예제가 되는 셈이야.
- `logits.view(-1,V)`와 `target.view(-1)`의 펼침 순서가 같아야 해. 둘 다 batch-major, time-minor로 펴서 `(b,t)`가 같은 행에 와야 해.

### 5) gradient

`∂L_t/∂z_t[k] = p_t[k] - 1[k = y_t]`.

`∂L/∂Z = (P - Y) / N`.

- 정답 클래스: `(p_y - 1)/N` (보통 음수)
- 나머지 클래스: `p_k/N` (양수)
- `X_flat`: `(N,C)`, `P_flat`: `(N,V)`, `Y_flat`: `(N,V)`이면 `∂L/∂W_out = (P_flat - Y_flat)^T X_flat / N` (shape `(V,C)`)
- `∂L/∂b_out = sum_i (p_i - y_i) / N` (shape `(V,)`). 이 저장소는 `bias=False`라 없어.

`W_out[y]`는 정답 토큰 `y`의 행이야. 그 행은 `(p_y - 1) x_t / N`만큼, 나머지 행은 `p_k x_t / N`만큼 업데이트돼. 그래서 정답 행이 가장 크게 움직이고, hidden `x_t`가 그 방향의 크기를 결정해. 모든 행이 업데이트되지만 정답 행의 부호와 크기가 특별한 거야.

### 6) 왜 이렇게 되는가

- `out_head`는 선형이야. hidden과 클래스 방향의 내적이 score라서 gradient가 단순해.
- softmax는 logits를 확률로 바꾸고, CE는 그 확률 중 정답 확률의 `-log`를 벌해. `p_y`가 1에 가까우면 0, 0에 가까우면 커져.
- gradient가 `p - onehot`인 이유는 softmax의 야코비안과 `-log`의 미분이 상쇄되기 때문이야. 그래서 정답 logit은 올리고 나머지는 내리는 단순한 방향이 나와.
- `logits.view(-1,V)`는 모든 위치를 독립 분류 문제로 만들어. CE가 위치별로 계산하고 평균할 수 있게 해줘.

### 7) 생성은 같은 logits의 다른 사용

- 학습: 모든 위치 logits `(B,T,V)` -> CE -> 스칼라 loss -> backward -> step.
- 생성: 마지막 위치 logits `(B,V)` -> softmax -> `(B,V)` -> argmax/multinomial -> `(B,1)` -> append -> `(B,T+1)` -> 반복 -> decode.
- 생성에는 target도 CE도 없어. 같은 logits를 마지막 위치에서만 골라 쓰는 거야.

## 9. smoke 생성이 깨져 보이는 이유

- 설정: `SMOKE_TRAIN`은 `num_epochs=1`, `batch_size=4`, 270 samples, 67 steps/epoch이야. `SMOKE_CONFIG`는 vocab 300, context 32, emb 64, 4 heads, 2 layers. 즉 smoke는 67 step만 보는 파이프라인 점검용이야.
- loss: Step 000000 `5.750` → Step 000060 `4.434`. `ln(300) ≈ 5.704`라서 시작 시점은 거의 uniform baseline에 가까워. 60 step 뒤에도 언어 모델로 볼 정도는 아니야.
- 재현: `data/smoke_ckpt.pth`와 `data/nsmc_bpe_vocab_smoke.json`으로 같은 prompt `'이 영화는'`을 넣었어. prompt ID는 `[268, 260, 295, 272]`이고 decode하면 `'이 영화는'`이야.
- 생성 ID는 `239, 260, 239, 239, 239, 240, ...`로 시작해. `239`는 `0xeb`(단독으로 UTF-8이 아님), `260`은 ` \xec`, `240`은 `0xec` 같은 byte 조각이야. 모델이 한국어 토큰 대신 UTF-8 바이트 조각을 뽑은 거야.
- `BPETokenizer.decode`는 모든 토큰 바이트를 이어 붙인 뒤 `decode("utf-8", errors="replace")`를 해. 그래서 유효한 앞부분 `'이 영화는'`은 남고, 깨진 뒷부분은 ``로 바뀌어. 토큰 하나가 깨진 게 아니라, 이어 붙인 전체 바이트 스트림 중 유효하지 않은 부분이 replace된 거야.
- 모델 confidence도 확인했어. 마지막 위치의 top-8 확률이 약 `0.026–0.042`이고 1위가 `0.0419`야. 다음 토큰을 확신할 정도로 학습되지 않았다는 뜻이야.
- 결론: tokenizer 버그가 아니라 smoke 모델이 67 step밖에 학습되지 않아서야. smoke 테스트는 "끝까지 실행되는가"를 보는 것이고, 문장 품질을 보는 테스트가 아니야. 더 긴 문장/품질을 보려면 Light/Basic으로 더 학습하거나 smoke의 `num_epochs`를 늘려. 생성 디버깅에서는 `token_ids_to_text`만 보지 말고 `id_to_token`과 토큰 ID를 같이 찍어. `errors="replace"`가 깨진 바이트를 숨기니까.
- 참고: 현재 `src/train.py`의 `plot_losses` 정의에 콜론이 빠져서 import/실행이 막히길래 고쳤어. 이번 출력 원인과는 별개야.

## 10. shape로 보는 전체 흐름과 `calc_loss_batch` 내부

### 1) 데이터: input과 target

- `create_dataloader_v1`은 `GPTDatasetV1`의 `(T,)` input/target을 묶어서 `input_batch (B,T)`, `target_batch (B,T)`를 만들어.
- target은 input을 한 칸 민 것: `input_seq = ids[start:start+T]`, `target_seq = ids[start+1:start+T+1]`.
- 위치 `t`의 target은 `input[t+1]`. 모델은 `x_0...x_t`를 보고 `x_{t+1}`을 맞혀. 예를 들어 `ids=[10,11,12,13,14]`, `T=3`이면 `input [10,11,12] -> target [11,12,13]`, `input [11,12,13] -> target [12,13,14]`야.
- input/target 모두 token ID라서 one-hot이 아니고, shape은 같아.

### 2) 모델 forward

| 단계 | shape |
|---|---|
| `in_idx` | `(B,T)` |
| `tok_emb(in_idx)` | `(B,T,C)` |
| `pos_emb(arange(T))` | `(T,C)` |
| `tok_emb + pos_emb` + dropout | `(B,T,C)` |
| `trf_blocks` | `(B,T,C)` |
| `final_norm` | `(B,T,C)` |
| `out_head` | `(B,T,V)` |

- `pos_emb`는 `(T,C)`라 `(B,T,C)`에 배치 방향으로 브로드캐스트돼. 배치의 같은 위치는 같은 위치 임베딩을 가져.
- 블록/LN/residual은 shape을 바꾸지 않아. 어텐션은 T방향으로 정보를 섞고, FFN은 토큰별 특징을 섞어.
- `out_head`는 C -> V라 각 위치의 다음 토큰 점수 V개가 생겨. `logits (B,T,V)`는 모든 위치의 점수지, 마지막 위치만 있는 게 아니야.

### 3) `calc_loss_batch` 내부

```python
logits = model(input_batch)                 # (B,T,V)
loss = F.cross_entropy(
    logits.view(-1, logits.size(-1)),        # (B*T, V)
    target_batch.view(-1)                   # (B*T,)
)
```

- `logits.size(-1)`은 V야. `view(-1,V)`는 B와 T를 `N=B*T`로 펴서 각 행을 독립적인 다음 토큰 분류 문제로 만들어. V는 마지막 축에 남아.
- `target_batch.view(-1)`은 `(B*T,)`야. 각 행에 정답 클래스 인덱스 하나가 있어. one-hot이 아니야.
- `F.cross_entropy`는 `(N,C)` 점수와 `(N,)` 인덱스를 받아. 내부적으로는:

```python
log_probs = F.log_softmax(logits, dim=-1)   # (N,V)
row_loss = -log_probs.gather(-1, targets[:, None]).squeeze(-1)  # (N,)
loss = row_loss.mean()                     # scalar
```

- 즉 log-softmax -> 정답 인덱스의 log 확률 선택 -> 음수 -> 평균이야. softmax를 따로 먼저 적용하면 안 돼. `cross_entropy`가 log-softmax를 내부에서 해. 로짓은 그대로 넘겨.
- loss는 스칼라이야. `loss.backward()`가 각 위치의 gradient를 `(p - onehot)/N`으로 계산하고, `optimizer.step()`이 갱신해. `calc_loss_batch` 자체는 loss만 만들고 backward/step은 하지 않아.
- 예: `B=2,T=3,V=5`이면 `logits (2,3,5) -> (6,5)`, target `(2,3) -> (6,)`. 6개 위치 loss의 평균이야.

### 4) 생성

- `idx (B,T0)` -> `idx_cond = idx[:, -context_size:]` `(B, min(T0,context_size))` -> model `(B, ctx, V)` -> `last_logits = logits[:, -1, :]` `(B,V)` -> softmax `(B,V)` -> argmax/multinomial `(B,1)` -> cat `(B,T0+1)` -> 반복.
- 학습은 모든 위치의 다음 토큰 target으로 CE를 계산하지만, 생성은 다음 토큰 하나면 되니까 마지막 위치만 써.
- `T0`는 현재 길이, `context_size`는 모델 최대 길이야. 실제 모델 입력 길이는 `min(T0, context_size)`야. `T0`가 더 크면 뒤에서 잘라서 최근 문맥만 보여줘.
- 생성에는 target도 CE도 없어. 다 끝나면 `token_ids_to_text`로 배치 차원을 없애고 디코딩해.

## 11. `generate` shape 점검과 용어

- `calc_loss_batch`: `logits (B,T,V) -> view(-1,V) (N,V)`, `target (B,T) -> view(-1) (N,)`, `N=B*T`. 맞음.
- `ln(V)` baseline: uniform guess -> `-log(1/V)=ln(V)`. V=200 -> 5.30; smoke V=300 -> 5.70. smoke step0 5.750은 근처.
- `generate`/`generate_text_simple`:
  - `idx (B,T0)`
  - `idx_cond (B, min(T0,context_size))`
  - `logits (B, min(T0,context_size), V)`
  - `last_logits (B,V)`
  - `next_token (B,1)`
  - `idx = cat(...,dim=1) (B,T+1)`
  - final `(B,T0+max_new_tokens)` unless EOS.
- 코드의 `# (B, context_size, V)` 주석은 `T0 < context_size`일 때 `min(T0,context_size)`로 고쳐야 해.
- `idx`는 텍스트가 아니라 token ID sequence. 최신 토큰은 `idx[:,-1]`, 최근 창은 `idx[:,-context_size:]`. 위치는 모델이 `arange`로 만듦.
- greedy는 `argmax(logits)`로 충분(softmax 순서 보존). sampling은 `softmax` -> `multinomial`.
- `max_new_tokens`는 새 토큰 개수(루프 횟수). 총 길이 `T0 + max_new_tokens` (EOS 전). `context_size`는 입력 창 최대 길이로 다른 개념.
- `context_length`(설정 이름과 일치), `max_context_length`, `block_size`, `window_size` 같은 이름을 쓸 수 있어. `max_length`는 `max_new_tokens`와 헷갈릴 수 있어.

## 12. 오늘 질문 보충: device, N/V, multinomial

### 1) 위치 인덱스와 device

- 위치 인덱스는 `0..T-1`인 정수 텐서야. `torch.arange(T, device=in_idx.device)`로 만들어.
- `in_idx`는 이미 모델/데이터가 있는 디바이스에 있어. `in_idx.device`는 “이 입력이 CPU인지 GPU인지”를 알려줘. `arange`에 그 device를 주면 위치 텐서도 같은 디바이스에 생겨.
- 디바이스가 다르면 `pos_emb(pos_idx)`나 `tok_emb + pos_emb`에서 device mismatch 오류가 나. 모델 파라미터는 이미 `.to(DEVICE)`로 디바이스에 있어.
- `forward` 안에서 `in_idx`를 디바이스로 옮기는 게 아니야. 학습 루프가 배치를 `.to(device)`로 옮겨. `forward`는 이미 디바이스에 있는 입력의 device를 보고 위치를 맞추는 거야.
- `device`는 데이터 입력이 아니라 “이 텐서가 사는 하드웨어 위치”야. 모델도 같은 device에 있어야 해.

### 2) N, V, target index

- `logits (B,T,V)`에서 `N = B*T`, `C = V = vocab_size`.
- `N`은 행 수, `V`는 한 행의 클래스 수야. `N`은 다음 토큰 예측의 총 개수: 배치 B개 시퀀스 × 각 시퀀스의 T개 위치.
- `target (B,T)`는 각 위치의 정답 토큰 ID. `target.view(-1)`은 `(N,)` 클래스 인덱스. one-hot이 아니야. `F.cross_entropy`는 각 행에서 그 인덱스의 log 확률만 골라.
- `F.cross_entropy` 내부: `log_softmax`로 각 행을 V개 확률로 바꾸고, target 인덱스의 log 확률을 골라, 음수를 내고, N개 행의 평균을 내.
- V는 손실 평균의 분모가 아니야. 손실은 행마다 하나이고, V는 그 행 안에서 클래스 후보 수야. 평균을 내는 건 N개 행이야. V까지 평균 내면 클래스 점수 전체를 평균 내는 게 되어 CE가 아니야.
- `view(-1,V)`에서 V를 없애면 안 되는 이유: CE의 클래스 축이 마지막 축이어야 해. V를 없애면 어떤 축이 클래스인지 알 수 없어.
- 예시: `B=2,T=3,V=5` -> `N=6`, 각 행 5개 클래스. 6개 행 loss의 평균.
- `ln(V)` 기준선: uniform이면 각 클래스 확률 `1/V`, CE `-ln(1/V)=ln(V)`. V=200 -> 5.30, V=300 -> 5.70.

### 3) generate의 min/ctx/T0

- `idx (B,T0)`: 지금까지 만든 token ID 시퀀스. T0는 시작 길이.
- `idx_cond = idx[:, -context_size:]`: 최근 `min(T0, context_size)`개. `ctx = min(T0, context_size)`.
- `context_size`는 모델의 최대 입력 길이(위치 임베딩 크기/문맥 창). `T0`는 현재 길이. `T0`가 더 크면 뒤에서 잘라서 최근 `context_size`만 보여줘.
- `logits[:, -1, :]`: 배치 전체를 유지하고 시간축 마지막 위치만 뽑아 `(B,V)`. 이 위치의 logits가 “다음 토큰” 예측이야.
- 위치는 `idx`에 저장되지 않아. 모델이 `arange(seq_len)`으로 새로 만들어. 그래서 `device=in_idx.device`가 중요해.
- `max_new_tokens`는 새로 만들 토큰 수(루프 횟수). 최종 길이는 `T0 + max_new_tokens` (EOS 전). `context_size`는 입력 창 최대 길이라 다른 개념.

### 4) greedy vs sampling

- greedy: `argmax(logits)`로 가장 큰 점수 하나. softmax는 단조라서 `argmax(softmax(logits))`와 결과가 같아. 그래서 greedy에서는 softmax를 생략해도 돼.
- sampling: `softmax(logits)`로 확률 분포 `(B,V)`를 만들고 `torch.multinomial(probs, num_samples=1)`로 확률에 비례해 토큰 ID 하나 `(B,1)`을 뽑아. 항상 최빈값을 고르는 게 아니라 확률적으로 뽑아. temperature는 분포의 날카로움, top-k는 후보 제한이야.
- `multinomial`은 “이 분포에서 하나를 뽑는다”는 뜻이야. 확률 합이 1이어야 하고, 각 토큰의 선택 확률이 그 확률값과 같아.
