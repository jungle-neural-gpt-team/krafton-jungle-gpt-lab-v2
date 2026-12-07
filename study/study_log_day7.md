# Day 7 학습 로그

- 날짜: 2026-12-07
- 브랜치: `eungi-day7` (`f98cb6a`), 기준: `3222980` (로컬 `eungi-day6`)
- 문서/PR 브랜치: `eungi-day7-docs` (`3c49da8`)
- 상태: 모델 작업 커밋 후 clean (이 학습 로그는 새로 추가), `origin/eungi-day7`과 동일, `tests/test_model.py` 21 passed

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
