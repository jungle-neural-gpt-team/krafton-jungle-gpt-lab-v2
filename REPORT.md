# REPORT — mini GPT LLM 구현

이 리포트는 제가(김소망) 과제의 TODO 함수를 구현하면서 판단한 내용과, 구현이 맞다고 믿을 수 있는 검증 근거를 정리한 것입니다. 코드는 길게 복사하지 않고 `파일:줄`로 가리킵니다. 실험 결과와 그래프 전체는 총정리 PR(#30)과 `experiments/` 폴더에 있고, 여기서는 구현과 검증에 필요한 것만 씁니다.

shape는 축 이름으로 씁니다. B는 batch 크기(한 번에 넣는 문장 조각 수), T는 문장 조각의 token 수(context 길이), C는 token 하나를 나타내는 벡터의 길이(emb_dim), H는 헤드 수, D는 헤드 하나의 벡터 길이(head_dim = C / H), V는 어휘 수(vocab_size)입니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| SW-AI반 | 1팀 | 김소망, 지영은, 김은기 | 세 사람이 각자 자기 이름 브랜치에서 Day 1부터 Day 8까지 TODO를 모두 구현했습니다. 코어타임(매일 오후 8시에서 9시)에 서로의 PR을 읽고 구현과 실험 결과를 비교했습니다. 마지막에 과제 TODO 구현 코드(`src/`)만 골라 main에 merge했습니다(PR #31). 실험 코드와 결과는 main에 넣지 않고 각자의 PR에 남겼습니다. |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

아래 숫자는 과제의 Light 설정(V = 1,000, T = 64, C = 128, H = 4, D = 32, 블록 2개, batch B = 8) 기준입니다.

1. **text -> UTF-8 bytes.** 컴퓨터는 글자를 그대로 계산할 수 없으므로, 토크나이저는 먼저 글을 UTF-8 bytes(0에서 255 사이의 숫자 목록)로 바꿉니다. 한글 한 글자는 UTF-8에서 3 bytes입니다. 그래서 "이 영화는 정말 좋았다"(공백 포함 11글자)는 30 bytes가 됩니다.
2. **bytes -> BPE token IDs.** BPE(바이트 쌍 인코딩) 토크나이저는 자주 붙어 나오는 bytes 쌍을 하나의 token으로 합치는 규칙 목록(merges)을 갖고 있습니다. 토크나이저가 이 규칙을 학습한 순서대로 적용하면, 30 bytes가 token 6개 `['이', ' 영화', '는', ' 정말', ' 좋았', '다']`가 됩니다(Light 어휘). token ID는 어휘 표에서 그 token의 번호입니다. Light 어휘 1,000개는 특수 token 4개(`<pad>`, `<unk>`, `<bos>`, `<eos>`) + byte 256개 + 학습한 merge 740개입니다.
3. **token IDs -> next-token Dataset.** GPT는 "앞 token들을 보고 다음 token을 맞히기"로 학습합니다. 그래서 `GPTDatasetV1`은 긴 token 목록에서 길이 T인 조각(input)을 자르고, 그 조각을 한 칸 오른쪽으로 민 조각을 정답(target)으로 씁니다. input의 위치 t에 대한 정답은 target의 위치 t, 즉 원래 목록에서 바로 다음 token입니다. DataLoader가 조각 B개를 묶으면 input과 target이 각각 (B, T) = (8, 64)가 됩니다. 사람이 정답을 따로 붙이지 않고 글 자체에서 정답을 만들기 때문에, 이것을 자기 지도 학습이라고 부릅니다.
4. **tok_emb + pos_emb -> (B, T, C).** token ID는 번호일 뿐이므로, 모델은 token 임베딩 표 `tok_emb`(V x C)에서 그 번호의 행(길이 C 벡터)을 꺼냅니다. 같은 token이라도 문장 속 위치에 따라 역할이 다르므로, 모델은 위치 임베딩 표 `pos_emb`(context_length x C)에서 위치 번호 0, 1, ..., T-1의 행을 꺼내 더합니다. (B, T, C)와 (T, C)를 더하면 브로드캐스팅으로 batch의 모든 조각에 같은 위치 벡터가 더해져 (B, T, C) = (8, 64, 128)이 됩니다.
5. **causal multi-head self-attention.** 셀프 어텐션은 각 token이 같은 문장의 다른 token들을 얼마나 참고할지 비율(attention weight)을 계산해서, 참고한 token들의 정보를 그 비율로 섞는 계산입니다. 멀티 헤드는 C = 128을 헤드 H = 4개로 나눠(헤드마다 D = 32), 헤드마다 따로 비율을 계산하게 합니다. 헤드마다 "위치 T개 x 위치 T개"의 비율 표가 생기므로 attention weight는 (B, H, T, T) = (8, 4, 64, 64)입니다. 코잘 마스크는 각 위치가 자기보다 뒤(미래) 위치를 보지 못하게 막습니다. 다음 token을 맞히는 문제에서 미래를 보면 정답을 보고 푸는 것이 되기 때문입니다. 헤드별 결과를 다시 이어 붙이고 출력 projection을 거치면 (B, T, C)로 돌아옵니다.
6. **TransformerBlock x N.** 트랜스포머 블록은 "층 정규화 -> 어텐션 -> 숏컷 더하기"와 "층 정규화 -> 피드 포워드 -> 숏컷 더하기"를 차례로 합니다. 어텐션은 token 사이에서 정보를 모으고, 피드 포워드는 token마다 모은 정보를 가공합니다. 블록은 입력과 출력의 shape가 (B, T, C)로 같아서 N개를 그대로 쌓을 수 있습니다(Light는 2개, Basic은 4개).
7. **final_norm -> out_head -> (B, T, V).** 마지막 층 정규화를 거친 뒤, 출력층 `out_head`(Linear C -> V)가 위치마다 "다음 token이 어휘 1,000개 각각일 점수"를 냅니다. 이 점수를 logits라고 합니다. shape는 (8, 64, 1000)입니다. logits에 softmax를 하면 확률이 됩니다.
8. **cross entropy loss / 다음 token 생성.** 학습할 때는 위치마다 정답 token의 확률 p를 보고 -log p를 계산해 평균 냅니다(크로스 엔트로피). 정답에 확률을 많이 줄수록 loss가 작아집니다. 생성할 때는 마지막 위치의 logits에서 다음 token 하나를 고르고, 그 token을 입력 뒤에 붙여 다시 넣기를 반복합니다.
9. **out_head 교체 -> (B, 2).** 감성 분류에서는 어휘 점수를 내던 출력층을 버리고, 점수 2개(부정, 긍정)를 내는 새 출력층으로 바꿉니다. 그러면 출력이 (B, T, 2)가 됩니다. 리뷰 하나에 답은 하나이므로 위치 하나만 골라야 합니다. 코잘 마스크 때문에 리뷰 전체를 본 위치는 마지막 실제 token뿐이므로, pad가 아닌 마지막 위치의 점수를 꺼내 (B, 2)를 만듭니다.

`python tools/selfcheck.py --day 7 --trace`로 Smoke 설정(B = 2, T = 8, C = 64, V = 300)의 흐름을 직접 확인했습니다.

```text
input ids        (2, 8)
tok_emb          (2, 8, 64)
pos_emb          (8, 64)
tok + pos        (2, 8, 64)
trf_blocks[0]    (2, 8, 64)
trf_blocks[1]    (2, 8, 64)
final_norm       (2, 8, 64)
out_head(logits) (2, 8, 300)
파라미터 수: 140,160
```

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

BPE(바이트 쌍 인코딩)는 "가장 자주 붙어 나오는 두 token을 새 token 하나로 합치기"를 어휘 수가 목표에 닿을 때까지 반복해서 어휘를 만드는 방법입니다. 처음 어휘는 특수 token 4개와 byte 256개(합 260개)이고, merge를 한 번 할 때마다 어휘가 1개 늘어납니다.

- **`get_pair_counts`** (`src/bpe.py:32-35`): `zip(ids, ids[1:])`로 바로 옆에 붙은 두 token의 쌍을 모두 훑고, 쌍마다 몇 번 나왔는지 사전에 셉니다. 예를 들어 `[1, 2, 1, 2, 3]`에서는 (1, 2)가 2번, (2, 1)과 (2, 3)이 1번씩입니다.
- **`merge_pair`** (`src/bpe.py:51-60`): 함수는 목록을 왼쪽부터 훑으면서, 지금 위치와 다음 위치가 고른 쌍과 같으면 새 ID 하나를 넣고 두 칸을 건너뜁니다. 같지 않으면 지금 token을 그대로 넣고 한 칸만 갑니다.
  - 틀리기 쉬운 점 1: 한 칸만 건너뛰면 `[5, 5, 5]`에서 (5, 5)를 겹쳐서 두 번 합치게 됩니다. 정답은 `[99, 5]`입니다. 두 칸을 건너뛰어야 한 token이 두 쌍에 동시에 쓰이지 않습니다.
  - 틀리기 쉬운 점 2: 마지막 위치에서는 다음 위치가 없으므로, `i + 1 < len(ids)`를 먼저 확인해야 IndexError가 나지 않습니다.
  - 함수는 입력 목록을 고치지 않고 새 목록을 만들어 돌려줍니다. 그래야 호출한 쪽의 원래 목록이 바뀌지 않습니다.
- **`train`의 병합 루프** (`src/bpe.py:111-122`): 반복마다 쌍의 빈도를 세고, 가장 자주 나온 쌍을 골라 새 token으로 등록한 뒤, 전체 목록에서 그 쌍을 합칩니다.
  - 판단 1 (빈도가 같을 때 고르는 규칙): 빈도가 같은 쌍이 여러 개면 ID가 작은 쌍을 고릅니다(`key=lambda p: (counts[p], -p[0], -p[1])`, `src/bpe.py:114`). 이 규칙이 다르면 merge 순서가 달라지고, 제공된 `data/*.json` 어휘와 다른 어휘가 나옵니다.
  - 판단 2 (멈추는 조건): 가장 높은 빈도가 2 미만이면 멈춥니다. 한 번만 나온 쌍을 합치면 글은 줄지 않고 어휘만 늘기 때문입니다.
  - 판단 3 (새 token 등록): 새 ID는 지금 어휘 크기(260, 261, ...)이고, 새 token의 bytes는 두 token의 bytes를 이어 붙인 것입니다. `id_to_token`, `token_to_id`, `merges` 세 곳을 모두 갱신해야 합니다. `encode`는 `merges`를 학습 순서대로 다시 적용하기 때문에, 한 곳이라도 빠지면 encode 결과가 달라집니다.
- 검증: `tests/test_bpe.py` 17개가 통과했고, 같은 글로 학습한 어휘가 제공된 Smoke·Light 어휘 파일과 정확히 같았습니다. Light 어휘(10만 자에서 1,000개)를 학습하는 데 노트북에서 약 25초가 걸렸습니다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- **`GPTDatasetV1.__init__`의 슬라이딩 윈도 루프** (`src/dataset.py:31-35`): 루프는 시작 위치 i를 0부터 stride 간격으로 옮기면서 `input = token_ids[i : i + max_length]`, `target = token_ids[i + 1 : i + max_length + 1]`을 자릅니다.
  - 판단 (반복 범위): `range(0, len(token_ids) - max_length, stride)`로 끝을 정했습니다. target은 input보다 한 칸 더 뒤까지 필요하므로, 마지막 시작 위치에서도 `i + max_length` 위치의 token이 존재해야 합니다. 끝을 `len(token_ids) - max_length + 1`로 잡으면 마지막 target이 한 칸 짧아집니다.
  - stride는 다음 조각을 몇 칸 뒤에서 시작할지입니다. stride = max_length면 조각이 겹치지 않고, stride가 작으면 조각이 겹쳐서 같은 token을 여러 번 보게 됩니다. Light(학습 token 82,106개, max_length 64, stride 64)에서는 조각 1,282개가 나오고, batch 8로 묶으면 epoch마다 160 step입니다.
- **Embedding** (구현 대상은 아니지만 흐름을 확인함): `tok_emb`는 (V, C) 표이고 token ID로 행을 꺼냅니다. `pos_emb`는 (context_length, C) 표이고 위치 번호로 행을 꺼냅니다. 노트북 셀에서 "같은 token 7이라도 위치가 다르면 최종 입력 벡터가 다르다"(같은지 비교한 결과 `False`)를 확인했습니다.
- 데이터 설정은 실험으로 정했습니다(총정리 PR 실험 1에서 4). 감성 분류에서 리뷰를 통째로 담으려면 max_length 128이 필요했습니다(Light 어휘에서 리뷰의 99.8%가 128 token 안에 들어감).

### 2.3 Attention (single-head, causal multi-head)

- **`scaled_dot_product_attention`** (`src/attention_practice.py:43-49`): 계산 순서는 다음과 같습니다.
  1. 점수: `queries @ keys.transpose(-2, -1)`로 (…, T, D) @ (…, D, T) -> (…, T, T)를 만듭니다. 행 i, 열 j는 "위치 i의 query와 위치 j의 key가 얼마나 비슷한가"입니다.
  2. 마스크: mask가 True인 칸(미래 칸)의 점수를 softmax 전에 `-inf`로 채웁니다. softmax에서 exp(-inf) = 0이 되므로 그 칸의 비율이 정확히 0이 됩니다.
  3. 나누기와 softmax: 점수를 √D로 나눈 뒤 마지막 축(key 방향)으로 softmax합니다. 그래서 각 행(query 하나)의 비율 합이 1입니다.
  4. 드롭아웃과 섞기: 드롭아웃이 있으면 비율에 적용한 뒤 `@ values`로 (…, T, T) @ (…, T, D) -> (…, T, D)를 만듭니다.
  - 판단 1 (√D로 나누는 이유): q·k의 크기는 D가 클수록 커집니다. 나누지 않으면 softmax가 한 칸에 몰립니다. 실험에서 D = 1024일 때 나누지 않으면 가장 큰 비율이 0.96이 됐고 점수 칸의 92%에서 기울기가 0이었습니다. 나누면 가장 큰 비율이 약 0.29였습니다.
  - 판단 2 (무엇을 돌려줄지): 함수가 돌려주는 `attn_weights`는 드롭아웃 전의 비율입니다. 그래야 "각 행의 합이 1"이라는 성질을 테스트와 시각화에서 그대로 확인할 수 있습니다. 정보를 섞는 계산에는 드롭아웃을 적용한 비율을 씁니다.
  - 틀리기 쉬운 점: softmax 축을 마지막 축이 아닌 곳으로 잡으면 행 합이 1이 아니게 되고, mask의 True/False를 반대로 쓰면 과거를 가리고 미래를 보게 됩니다.
- **`MultiHeadAttention.forward`** (`src/attention.py:66-78`):
  1. `W_query(x)`로 (B, T, C) -> (B, T, C)를 만든 뒤, `view(B, T, H, D)`로 마지막 축을 "헤드 H개 x D"로 나누고, `transpose(1, 2)`로 (B, H, T, D)를 만듭니다. key와 value도 같은 순서로 만듭니다. 헤드 축을 앞으로 옮겨야 `@` 한 번으로 헤드마다 따로 (T, T) 점수 표가 만들어집니다.
  2. 마스크는 `self.mask.bool()[:T, :T]`로 입력 길이 T만큼 자릅니다(`src/attention.py:71`). 생성할 때처럼 T가 context_length보다 짧아도 동작해야 하기 때문입니다.
  3. 위의 `scaled_dot_product_attention`을 불러 context (B, H, T, D)와 weights (B, H, T, T)를 받습니다.
  4. `transpose(1, 2)`로 (B, T, H, D)로 되돌리고, `.contiguous()`를 한 뒤 `view(B, T, C)`로 헤드를 이어 붙입니다(`src/attention.py:74`). 마지막으로 `out_proj`(Linear C -> C)가 헤드들의 결과를 섞습니다.
  - 틀리기 쉬운 점 1: `transpose` 뒤에 바로 `view`를 하면 RuntimeError가 납니다(5절). transpose는 메모리 속 숫자 순서를 바꾸지 않고 읽는 순서만 바꾸기 때문입니다.
  - 틀리기 쉬운 점 2: transpose 없이 (B, T, C)를 바로 `view(B, H, T, D)`로 바꾸면 shape는 맞지만 서로 다른 위치의 숫자가 한 헤드에 섞입니다. 오류가 나지 않아서 더 위험합니다.
- 검증: `tests/test_attention_practice.py`와 `tests/test_attention.py`가 통과했고, 교재 p.124의 멀티 헤드 출력 예시를 같은 값으로 재현했습니다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- **`LayerNorm.forward`** (`src/model.py:40-42`): 함수는 token 벡터 하나(마지막 축 C개)의 평균과 분산을 구해, 평균 0, 분산 1이 되도록 바꾼 뒤 학습하는 `scale`을 곱하고 `shift`를 더합니다.
  - 판단: 분산은 `unbiased=False`(n으로 나누는 분산)를 씁니다. PyTorch의 `nn.LayerNorm`과 숫자를 맞추기 위해서입니다. `keepdim=True`로 (…, 1) shape를 유지해야 (…, C)에서 바로 빼고 나눌 수 있습니다.
  - 정규화하는 축은 batch가 아니라 마지막 축(feature)입니다. token마다 따로 정규화하므로 batch 크기와 상관없이 같은 결과가 나옵니다.
- **`FeedForward.__init__`** (`src/model.py:62-66`): `Linear(C -> 4C) -> GELU -> Linear(4C -> C)`입니다. token마다 따로 적용되므로 위치끼리 정보를 섞지 않습니다.
  - 틀리기 쉬운 점: 활성화 함수를 빼면 Linear 두 개가 Linear 하나와 같은 계산이 되어, 4배로 넓힌 의미가 없어집니다.
- **`TransformerBlock.forward`** (`src/model.py:94-105`): 사전 층 정규화(Pre-LN) 순서입니다.
  - `shortcut = x` -> `norm1` -> `att` -> `drop_shortcut` -> `x + shortcut`
  - `shortcut = x` -> `norm2` -> `ff` -> `drop_shortcut` -> `x + shortcut`
  - 판단: shortcut에는 각 경로에 들어가기 직전의 x를 보관해야 합니다. 두 번째 shortcut을 새로 저장하지 않고 블록 입력을 그대로 쓰면, 어텐션 결과가 두 번째 숏컷에서 빠집니다.
  - 실험으로 확인한 이유: 층 정규화를 빼면 큰 학습률에서 기울기가 폭주해 loss가 nan이 됐고, 사후 층 정규화(Post-LN)는 깊은 모델에서 입력 쪽 블록의 기울기가 사라졌습니다. 숏컷을 빼면 입력 쪽 블록에 기울기가 거의 전달되지 않았습니다(교재 그림 4-12의 0.0002 vs 0.22를 그대로 재현).
- **`GPTModel.forward`** (`src/model.py:131-139`): (B, T) -> `tok_emb` (B, T, C) + `pos_emb` (T, C) -> `drop_emb` -> `trf_blocks` -> `final_norm` -> `out_head` (B, T, V).
  - 판단: 위치 번호 `torch.arange(seq_len, device=in_idx.device)`를 입력과 같은 device에 만들었습니다(`src/model.py:133`). GPU에서 입력은 GPU에, 위치 번호는 CPU에 있으면 오류가 나기 때문입니다. 또 `seq_len`을 입력에서 읽어야 생성할 때처럼 짧은 입력도 처리할 수 있습니다.
  - 모델은 logits에 softmax를 하지 않고 그대로 돌려줍니다. loss 함수(`cross_entropy`)가 내부에서 softmax를 하기 때문입니다.
- **`calc_loss_batch`** (`src/train.py:43-46`): 함수는 logits (B, T, V)를 `flatten(0, 1)`로 (B·T, V)로, target (B, T)를 `flatten()`으로 (B·T,)로 펴서 `cross_entropy`에 넣습니다. `cross_entropy`는 "(N, 클래스 수) 점수와 (N,) 정답"을 받기 때문입니다.
  - 틀리기 쉬운 점: logits와 target을 서로 다른 순서로 펴면 위치와 정답이 어긋납니다. 그래도 오류는 나지 않으므로, 초기 loss가 ln(V) 근처인지로 확인합니다(3절).
- **`generate_text_simple`** (`src/model.py:158-165`): 반복마다 다음을 합니다.
  1. `idx[:, -context_size:]`로 모델이 볼 수 있는 길이만큼 뒤쪽을 자릅니다. 위치 임베딩 표가 context_length 행까지만 있기 때문입니다.
  2. `torch.no_grad()` 안에서 logits를 구합니다. 생성에는 기울기가 필요 없기 때문입니다.
  3. 마지막 위치의 logits (B, V)만 꺼내 `argmax`로 1등 token (B, 1)을 고릅니다(greedy).
  4. `torch.cat`으로 입력 뒤에 붙여 (B, T+1)을 만듭니다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- **`prepare_for_classification`** (`src/finetune.py:100-108`):
  1. 모든 파라미터의 `requires_grad`를 `False`로 바꿉니다(얼리기). 얼린 파라미터는 기울기를 계산하지 않고 옵티마이저도 고치지 않지만, forward 계산에는 그대로 쓰입니다.
  2. `out_head`를 `nn.Linear(emb_dim, num_classes)`로 바꿉니다. emb_dim은 기존 out_head의 `in_features`에서 읽어서, 모델 크기(192나 288)를 코드에 직접 적지 않아도 되게 했습니다. 새로 만든 층은 기본으로 학습 가능합니다.
  3. 마지막 TransformerBlock과 `final_norm`의 파라미터를 다시 학습 가능으로 바꿉니다.
  - 판단: 과제 TODO와 교재는 "마지막 블록 + final_norm + 새 출력층"만 학습합니다. 저는 TODO 함수는 이 규칙대로 두었습니다. 실험에서는 전체를 학습하는 쪽이 test 정확도가 더 높았습니다(전체 78.7% vs 마지막 블록+norm+head 76.6% vs head만 70.1%, 학습 범위마다 알맞은 학습률을 검증 데이터로 골라 비교). 최종 코드에서 범위를 바꿀지는 팀과 정할 질문으로 남겼습니다.
- **`last_token_logits`** (`src/finetune.py:130-134`):
  1. `logits = model(input_batch)` -> (B, T, 2)
  2. `valid = input_batch != pad_token_id` -> (B, T), 실제 token 자리만 True
  3. `positions = torch.arange(T)` -> (T,)
  4. `(valid * positions).max(dim=1).values` -> (B,), 실제 token 자리의 위치 번호 중 가장 큰 값 = 마지막 실제 token의 위치
  5. `logits[torch.arange(B), last]` -> (B, 2)
  - 판단 (교재의 `[:, -1, :]`를 쓰지 않은 이유): 리뷰 길이가 제각각이라 짧은 리뷰 뒤를 pad(0번)로 채웁니다. 교재처럼 맨 마지막 위치를 쓰면 pad 자리의 점수를 읽게 되고, 같은 리뷰라도 pad 길이가 달라지면 결과가 달라집니다. 실험에서 학습 때(128까지 pad)와 같은 길이로 평가하면 두 방법이 74.5% 근처로 같았지만, 평가할 때 pad 길이만 64로 바꾸면 교재 방식은 67.8%로 떨어졌고 우리 방식은 74.6% 그대로였습니다.
  - 판단 (위치 번호를 곱해 최댓값을 구한 이유): `valid`에 위치 번호를 곱하면 pad 자리는 0, 실제 token 자리는 자기 위치 번호가 됩니다. 그 최댓값이 바로 "True인 마지막 칸"입니다. 모든 칸이 pad인 경우에도 0이 되어 오류 없이 위치 0을 읽습니다.
  - `positions`와 `torch.arange(B)`는 모두 `input_batch.device`에 만들어 device를 맞췄습니다.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): **84 passed** (`pytest tests`도 84 passed). main에 merge하기 전에, main 위에 구현 코드만 올린 상태에서 다시 확인했습니다.
- 초기 loss와 `ln(vocab_size)` 비교: 학습 전 모델은 모든 token에 거의 같은 확률(1/V)을 주므로, 정답의 확률이 1/V이고 loss는 -log(1/V) = ln(V) 근처여야 합니다. 노트북의 Day 7 검증 1 셀과 같은 방법(무작위 token 4 x 16개)으로 재었습니다.

  | 설정 | 초기 loss | ln(V) |
  |---|---|---|
  | Smoke (V = 300) | 5.826 | 5.704 |
  | Light (V = 1,000) | 6.968 | 6.908 |
  | Basic (V = 3,000) | 8.246 | 8.006 |

  세 설정 모두 ln(V)보다 0.06에서 0.24만큼 큽니다. 초기 가중치가 무작위라 점수가 완전히 같지 않아서, 정답에 1/V보다 조금 작은 확률을 주는 경우가 생기기 때문입니다. 실제 리뷰 데이터로 잰 학습 직후의 첫 val loss도 Light 7.079, Basic 8.168로 ln(V) 근처였습니다.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
  - mask 적용 전·후 (MultiHeadAttention, 입력 token 5개, 헤드 0의 비율 표):

    ```text
    causal_mask=True                         causal_mask=False
    [1.000 0.000 0.000 0.000 0.000]          [0.031 0.126 0.422 0.145 0.276]
    [0.447 0.553 0.000 0.000 0.000]          [0.158 0.196 0.246 0.205 0.195]
    [0.695 0.215 0.090 0.000 0.000]          [0.532 0.165 0.069 0.169 0.065]
    [0.167 0.231 0.323 0.279 0.000]          [0.142 0.196 0.274 0.236 0.153]
    [0.172 0.194 0.188 0.172 0.274]          [0.172 0.194 0.188 0.172 0.274]
    ```

    mask를 켜면 대각선 위쪽(미래 칸)의 비율 합이 정확히 0이었고, 끄면 4.116이었습니다. 마지막 행(위치 4)은 볼 미래가 없으므로 두 표에서 같습니다.
  - 미래 token 변경 실험 1 (`scaled_dot_product_attention`, 입력 5개): 위치 3, 4의 입력만 바꿨을 때 위치 0에서 2의 출력은 완전히 같았고(`allclose` True), 위치 3, 4의 출력만 달라졌습니다.
  - 미래 token 변경 실험 2 (GPTModel 전체, Smoke 설정, token 10개): 위치 6에서 9의 token만 바꿨을 때 위치 0에서 5의 logits가 완전히 같았습니다. 바꾼 위치의 logits는 최대 1.79 달라졌습니다. 블록 2개를 거쳐도 미래 정보가 과거 위치로 새지 않는다는 뜻입니다.
  - 코잘 마스크를 끄고 학습하면 학습 loss는 훨씬 낮아지지만(답을 보고 맞히기 때문), 실제로 다음 token을 생성하면 엉뚱한 글이 나왔습니다(총정리 PR 실험 19).
- tiny-batch overfit: 초기 loss **5.718** -> 최종 loss **0.0030** (**200** step)
  - 조건: Smoke 설정, 무작위 token batch 하나(2 x 8), AdamW 학습률 3e-3, 같은 batch를 200번 반복 학습.
  - 50 step에서 이미 0.0134로, 노트북이 기준으로 제시한 "초기의 30% 이하"보다 훨씬 낮았습니다.
  - 확인한 것: forward에서 loss까지 계산 그래프가 끊기지 않고 연결되어 있고, 기울기가 파라미터까지 전달되고, 옵티마이저가 파라미터를 실제로 고친다는 것.
  - 확인하지 못하는 것: 모델은 무작위 token을 외웠을 뿐이므로, 일반적인 규칙을 배울 수 있는지(val loss가 내려가는지)는 알 수 없습니다. 그것은 4절의 실제 데이터 학습으로 확인했습니다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

세 규모 모두 과제의 설정(`src/configs.py`의 `*_CONFIG`, `*_TRAIN`, `*_DATA`)을 그대로 써서 끝까지 실행했습니다. 그 뒤 Basic 데이터로 사전 학습 모델을 개선한 결과도 함께 적습니다. loss 변화는 학습 중 첫 평가 -> 마지막 평가입니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 완료: 학습 글 5,000자, batch 4, 학습률 1e-3, 1 epoch | 5.750 -> 4.316 | 5.802 -> 4.433 |
| Light | 1000 | 64 | 660,224 | 800 | 완료: 학습 글 10만 자, batch 8, 학습률 3e-4, 5 epoch | 7.080 -> 5.214 | 7.079 -> 5.416 |
| Basic | 3000 | 128 | 2,954,112 | 784 | 완료: 사전 학습 글 전체(학습 token 804,021개), batch 16, 학습률 3e-4, 2 epoch | 8.171 -> 6.227 | 8.168 -> 6.318 |
| (추가) 개선한 Basic | 3000 | 128 | 5,758,272 | 11,760 | 완료: Basic 데이터, emb 288, 학습률 1e-3, dropout 0.4, 30 epoch, warmup + cosine | 7.295 -> 4.409 | 7.307 -> 5.284 |

- 실행 환경 (로컬 CPU / Colab GPU 등):
  - Smoke, Light: 내 노트북 CPU (Windows, Python 3.12, PyTorch CPU 버전). Smoke 학습은 약 2초, Light 학습은 약 67초 걸렸습니다.
  - Basic: Colab T4 GPU. 우리 BPE로 Basic 어휘(3,000개)를 학습하는 데 약 34분(2,065초), 학습 글을 token으로 바꾸는 데 약 16분(953초)이 걸렸고, 2 epoch 학습 자체는 약 47초였습니다. 개선한 Basic 모델의 학습(30 epoch)은 약 9분이었습니다.
  - 감성 분류 미세 튜닝: 실험은 내 노트북 CPU에서 했습니다(리뷰 1만 개 학습에 약 19분). 최종 분류 모델(리뷰 137,996개)은 Colab T4 GPU에서 약 21분(1,250초) 학습했습니다.
- loss curve: (이미지 첨부)

  ![규모별 loss 곡선](experiments/4_pretraining/plots/scale_loss_curves.png)

  - 네 그래프 모두 train loss와 val loss가 함께 내려갑니다. 모델이 학습 데이터만 외우는 것이 아니라, 처음 보는 검증 데이터도 더 잘 맞히게 됐다는 뜻입니다. 회색 점선은 ln(V)이고, 학습 시작 loss가 그 근처에서 출발합니다.
  - Light와 Basic 곡선은 100 step 근처에서 잠시 평평해집니다(Light 약 6.25, Basic 약 7.29). 이 높이는 "token이 나오는 비율만 아는 모델"(유니그램 모델)의 loss와 같습니다. 모델이 먼저 token 빈도를 배우고, 그다음에 앞 문맥을 쓰기 시작하면서 이 구간을 빠져나옵니다(총정리 PR 실험 14, 유니그램 플래토).
  - Basic(2 epoch)은 마지막까지 loss가 빠르게 내려가고 있어서 아직 덜 배운 상태였습니다. 그래서 모델 크기, 학습률, epoch을 키우고 dropout으로 과적합을 막아 val loss를 6.318에서 5.284로 낮췄습니다. 이 모델이 미세 튜닝에 쓴 파운데이션 모델입니다. 오른쪽 그래프에서 train과 val의 차이가 벌어지는 것은 데이터를 30번 반복해서 본 결과이고, val loss는 끝까지 조금씩 내려가거나 평평했습니다(가장 낮은 값 5.284, 11,368 step).
  - 그래프 만드는 코드: `python experiments/4_pretraining/plot_scales.py` (Smoke는 이 코드가 다시 학습하고, 나머지는 저장된 결과를 읽습니다. 숫자는 `experiments/4_pretraining/results/scale_summary.txt`에 있습니다.)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
  - 모델: 개선한 Basic 모델(파운데이션 모델, val loss 5.284)
  - 생성 방식: greedy(항상 1등 token 고르기)
  - 결과 ("/"는 줄바꿈, 앞부분만):

    | prompt | 결과 |
    |---|---|
    | 이 영화는 | 이 영화는 처음부터 끝까지 봤다. 그랬다. / 정말 재미있게 봤던 기억이 나네요.. / 정말 재미있어요\~^^ |
    | 진짜 최악 | 진짜 최악이다.. / 진짜 재미없음... / 이렇게 재미없어..진짜 재미없어..진짜..진짜.. |
    | 아이들이 좋아할 | 아이들이 좋아할듯.. / 아름다운 영화.. 정말 최고였어요.. 정말 재밌네요.. |

  - 한 줄 한 줄이 리뷰처럼 읽히고, "진짜 최악" 뒤에는 부정적인 분위기를 이어 갑니다. 개선하기 전의 Basic 모델(val loss 6.318)은 "이뚱한 느낌"처럼 없는 말을 만들었습니다.
  - 항상 1등만 고르면 "진짜..진짜.."처럼 같은 구절을 반복합니다. temperature(확률을 얼마나 고르게 펼지)와 top-k(상위 몇 개 중에서 뽑을지)를 쓰면 반복이 줄고 다양해지는 대신, temperature가 높으면 문장이 어색해졌습니다(총정리 PR 실험 28).
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
  - backbone: 위의 개선한 Basic 파운데이션 모델(emb 288, 헤드 6개, 블록 4개). 출력층만 `Linear(288, 2)`로 바꿔 파라미터는 4,894,850개입니다.
  - 데이터: 과제가 준 NSMC 감성 학습 리뷰 전부(train 137,996개), validation은 앞부분 2천 개, test는 앞부분 1만 개(긍정 비율 약 50%)
  - max_length: 128 (Basic context와 같음), 분류 위치: 마지막 실제 token
  - 학습: 전체 파라미터 학습, AdamW 학습률 5e-5, weight decay 0.1, batch 8, dropout 0.1, 3 epoch (51,747 step), seed 2
  - 학습률, batch, 학습 범위 같은 설정은 리뷰 1만 개로 validation 정확도를 비교해 골랐고, 그 설정 그대로 리뷰 수만 늘렸습니다. test는 마지막에 한 번만 봤습니다.
- 감성 분류 loss, 관찰 정확도, 예측 예시:
  - loss: train(배치 20개 평균) 0.820 -> 0.314, validation 0.763 -> 0.361, test 0.355
  - 정확도: validation 최고 84.0%, **test 83.7%** (찍으면 50%)
  - 학습 리뷰 수에 따른 test 정확도: 1만 개 79.0% -> 3만 개 81.6% -> 6만 개 82.5% -> 137,996개 83.7%. 리뷰를 두 배로 늘릴 때마다 약 1%p씩 올랐습니다(`python experiments/5_finetuning/plot_data_size.py`, 그래프 `experiments/5_finetuning/plots/data_size.png`). 리뷰가 많아지면 같은 3 epoch이라도 step 수도 함께 늘어나므로, "데이터를 더 많이, 더 오래 본 효과"입니다.
  - 비교 (리뷰 1만 개 기준): 같은 구조를 무작위 가중치에서 시작하면 test 74.1%였습니다. 사전 학습의 효과는 감성 데이터가 적을수록 컸습니다(리뷰 1천 개에서 72.4% vs 60.5%).
  - 예측 예시 (`python experiments/5_finetuning/classify.py data_n137996_s2 "리뷰"`):

    ```text
    [긍정  95.7%] 배우 연기가 정말 좋았다
    [부정  98.8%] 시간 아깝다
    [긍정  97.9%] 기대 안 했는데 생각보다 재밌네
    [긍정  68.8%] 스토리는 별로인데 영상미는 최고
    ```

    모델은 "안"이라는 부정어가 있어도 긍정으로 맞혔고, 칭찬과 불만이 섞인 리뷰에서는 확신이 69%로 내려갔습니다. 모델이 99% 이상 확신하며 틀린 리뷰 중 상당수는 "재미있게 잘 봤습니당 ㅎㅎ"처럼 사람이 읽어도 긍정인데 데이터의 정답이 부정인 경우였습니다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| `RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.` (멀티 헤드 결과를 이어 붙일 때) | (B, H, T, D) = (1, 2, 3, 2) tensor를 `transpose(1, 2)`한 뒤 `view(1, 3, 4)` | transpose한 tensor는 shape가 (1, 3, 2, 2)이지만 `is_contiguous()`가 False입니다. 메모리에는 여전히 (H, T, D) 순서로 숫자가 놓여 있어서, (T, H·D) 순서로 이어 읽을 수 없습니다. | transpose는 숫자를 옮기지 않고 읽는 순서(stride)만 바꿉니다. view는 메모리 순서를 그대로 쓰는 함수라서, 순서가 맞지 않으면 거부합니다. | `.contiguous()`로 숫자를 새 순서대로 복사한 뒤 view했습니다(`src/attention.py:74`). shape (1, 3, 4) 확인, `tests/test_attention.py` 통과, 교재 p.124 출력 재현. |
| 오류 메시지 없음. 교재 방식 `[:, -1, :]`로 분류하면, 같은 리뷰인데 pad 길이에 따라 예측이 달라짐 | "정말 재미있는 영화"를 encode하고 pad 2개를 붙인 batch와 pad 8개를 붙인 batch | 불변조건 "같은 문장은 pad 길이와 상관없이 같은 logits"가 깨졌습니다(`allclose` False). test에서 학습 때와 같은 128까지 pad하면 74.4%였지만, 64까지만 pad하면 67.8%로 떨어졌습니다. | `[:, -1, :]`는 리뷰의 마지막 token이 아니라 batch의 맨 마지막 위치(pad 자리)를 읽습니다. 모델은 "위치 127에서 판단하는 법"을 배웠는데, pad 길이가 바뀌면 다른 위치에서 판단하게 됩니다. | pad가 아닌 마지막 위치를 찾아 그 점수를 읽도록 구현했습니다(`src/finetune.py:130-134`). 두 batch의 logits가 같았고(`allclose` True), pad 길이를 바꿔도 test 74.6%로 그대로였습니다. `tests/test_finetune.py` 통과. |
| `FileNotFoundError` (실험 폴더를 주제별로 정리한 뒤, 예전에 저장한 분류 모델을 불러올 때) | `python experiments/5_finetuning/classify.py full_s1 "리뷰"` | 분류 모델 checkpoint 안에 저장된 파운데이션 모델 경로가 옛 폴더(`experiments/day7_basic_results/...`)를 가리켰습니다. 불변조건 "checkpoint가 가리키는 backbone 파일이 존재한다"가 깨졌습니다. | 경로를 checkpoint 안에 절대 경로로 저장해 두었기 때문에, 폴더 이름을 바꾸자 그 경로가 사라졌습니다. | 저장된 경로가 없으면 같은 파일 이름을 새 폴더에서 찾도록 했습니다(`experiments/5_finetuning/run.py:36`). 데모가 다시 정상으로 실행됐습니다. |
| 오류 메시지 없음. batch 크기별 처리 시간 그래프에서 batch 32가 batch 16보다 느리게 나옴 | Light 데이터, batch 4·8·16·32로 샘플 640개 처리 시간을 한 번씩만 잰 경우 | 측정할 때마다 시간이 수 ms씩 달라서, 한 번 잰 값으로는 크기 순서가 뒤집혔습니다. 불변조건 "같은 조건을 다시 재면 비슷한 값이 나온다"가 깨졌습니다. | 첫 실행은 메모리 준비 등으로 느리고, 수십 ms짜리 측정은 다른 프로그램의 영향도 받습니다. | 준비 실행 3번 뒤 20번 재서 중앙값을 쓰도록 바꿨습니다. 결과(60, 54, 48, 49 ms)의 차이는 측정 흔들림 수준이어서, 속도 차이는 결론으로 쓰지 않고 step 수와 메모리만 결론으로 썼습니다. |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 『밑바닥부터 만들면서 배우는 LLM』 2장에서 6장 | 메인 교재. BPE와 데이터 준비(2장), 어텐션(3장), GPT 구조(4장), 사전 학습(5장), 분류 미세 튜닝(6장) | Day마다 해당 절을 먼저 읽고 필기했습니다. 연습문제 3.2 등은 직접 풀었습니다. | 교재 예제 출력을 같은 값으로 재현했습니다(p.124 멀티 헤드 출력, 그림 4-12의 기울기 0.0002 vs 0.22). |
| AI (Claude) - 개념 설명 | BPE 동작(예시 글 "aaabdaaabac"로 10단계), √d_k로 나누는 이유, view/transpose의 shape 흐름, LayerNorm과 숏컷, 미세 튜닝에서 얼리기 | 교재를 읽고 이해가 안 되는 부분을 구체적으로 질문했습니다. selfcheck의 "스스로 답해 보세요" 질문에 먼저 답을 써 봤습니다. | 3-token 예시("나는/밥을/먹었다", d_out 4, 헤드 2개)를 손으로 따라가며 shape를 적었습니다. 설명만으로 납득되지 않은 것(피드 포워드가 왜 필요한지, GELU가 ReLU보다 나은 이유)은 실험으로 직접 확인했습니다. |
| AI (Claude) - TODO 코드 작성 | 12월 1일 코치님이 허용한 뒤, TODO 함수의 코드를 AI가 작성 | 해당 절을 교재로 먼저 읽고, 함수가 무엇을 받아 무엇을 돌려줘야 하는지 설명할 수 있게 된 뒤 맡겼습니다. | 코드를 줄마다 복기하며 사용한 함수와 shape 변화를 설명할 수 있을 때까지 확인했습니다. `selfcheck --all` 84개 통과, BPE 결과와 제공 어휘의 일치, 초기 loss와 tiny-batch overfit, causal mask를 3절처럼 확인했습니다. |
| AI (Claude) - 실험 설계와 실행 | 실험 스크립트 작성과 실행, 그래프 그리기, 결과 정리 | 실험 질문은 제가 정했습니다(예: 층 정규화·숏컷·GELU·피드 포워드를 빼면 책 말대로 되는가, 블록 안 순서를 바꾸면 어떻게 되는가, 사전 학습이 정말 도움이 되는가). | 결론을 쓰기 전에 seed 흔들림보다 큰 차이인지, step 수를 맞췄는지, 비교하는 모델마다 알맞은 학습률을 골랐는지 확인했습니다. 결론이 나오지 않는 실험은 조건을 바꿔 다시 돌렸고, 최종적으로 공정한 실험만 남겼습니다. |
| 동료 (김은기님) | PR #4: heap과 linked list로 BPE 학습을 빠르게 만든 코드 | 우리 BPE와 결과가 같은지부터 확인했습니다. | 테스트 17개 통과와 어휘 일치를 확인했습니다(Light 학습 1.1초 vs 우리 구현 25초). 과제 TODO 구조와 달라서 이번 main merge에는 넣지 않았고, 최종 정리 뒤 팀이 함께 공부하기로 했습니다. |
| 동료 (지영은님) | PR #3: 어휘 수와 학습 글 양 중 무엇이 token 수를 바꾸는지(2 x 2 비교), PR #9: stride를 줄이면 앞 문맥이 긴 예측이 늘어난다는 관찰 | 같은 주제의 실험을 제 브랜치에서 돌려 비교했습니다. | 제 결과와 같은 방향인지 확인하고, stride 실험의 해석(겹치게 자르면 token이 더 긴 앞 문맥을 보고 예측될 기회가 생김)에 반영했습니다. |

---

## 7. 회고

- 이해한 개념:
  - **GPT는 "다음 token 맞히기" 하나로 학습한다.** 사람이 정답을 붙이지 않고 글을 한 칸 밀어서 정답을 만들기 때문에, 많은 글로 학습할 수 있습니다. 학습 전 loss가 ln(V)인 이유도 "모든 token을 같은 확률로 찍는 상태"로 설명할 수 있게 됐습니다.
  - **어텐션은 비율 표를 만들어 정보를 섞는 계산이다.** q·k로 비슷한 정도를 재고, √d_k로 나눠 softmax가 한쪽에 몰리지 않게 하고, 코잘 마스크로 미래 칸을 0으로 만들고, 그 비율로 v를 섞습니다. 멀티 헤드는 이 비율 표를 여러 개 두어, 헤드마다 서로 다른 token을 따로 볼 수 있게 합니다.
  - **트랜스포머 블록의 부품은 깊게 쌓기 위한 장치다.** 실제로 일을 하는 것은 어텐션(모으기)과 피드 포워드(가공하기)이고, 층 정규화와 숏컷은 깊게 쌓아도 기울기가 폭주하거나 사라지지 않게 지킵니다. 부품을 하나씩 빼 보는 실험으로 이것을 직접 확인했습니다.
  - **shape를 축 이름으로 따라가는 법.** (B, T, C) -> (B, T, H, D) -> (B, H, T, D)처럼 축 이름을 붙이면, view와 transpose의 순서를 왜 지켜야 하는지 설명할 수 있었습니다.
  - **실험을 공정하게 비교하는 법.** seed 흔들림보다 작은 차이는 결론으로 쓰지 않고, step 수를 맞추고, 모델마다 알맞은 학습률을 검증 데이터로 고르고, test는 마지막에 한 번만 봐야 한다는 것을 실험을 다시 하면서 배웠습니다.
  - **미세 튜닝에서 바뀌는 것.** 출력층과 "어느 위치의 점수를 읽을지"만 바뀌고 loss는 그대로 크로스 엔트로피입니다. 사전 학습은 감성 데이터가 적을수록 큰 도움이 됐습니다.
- 남은 질문:
  - 블록 안 순서를 바꾼 실험에서 피드 포워드를 먼저 두는 쪽(FF -> 어텐션)이 아주 조금 좋았습니다. GPT가 왜 어텐션을 먼저 두는지, 더 큰 모델에서도 같은 결과가 나오는지 궁금합니다.
  - ReLU는 기울기가 0인 칸(죽은 칸)을 많이 만들었지만, 우리 규모에서는 loss 차이로 크게 이어지지 않았습니다. 큰 모델에서는 이 차이가 얼마나 커지는지 궁금합니다.
  - 헤드 수는 어텐션만 있는 장난감 문제에서는 중요했지만, 피드 포워드까지 있는 전체 블록에서는 차이가 보이지 않았습니다. 모델이 덜 배운 탓인지, 피드 포워드가 그 역할을 대신하기 때문인지 아직 구분하지 못했습니다.
  - 과제 TODO처럼 마지막 블록만 학습하는 것과 전체를 학습하는 것 중 최종 코드에 무엇을 둘지 팀과 정해야 합니다.
- 다시 구현할 때 확인할 것:
  - BPE: 빈도가 같을 때 고르는 규칙, `merge_pair`에서 두 칸 건너뛰기, 새 token을 세 곳(`id_to_token`, `token_to_id`, `merges`)에 모두 등록했는지.
  - Dataset: target이 input보다 정확히 한 칸 뒤인지, 마지막 조각의 target이 짧아지지 않는지.
  - Attention: softmax 축이 마지막 축인지, mask의 True가 "가릴 칸"인지, transpose 뒤에 `.contiguous()`를 했는지, mask를 입력 길이 T만큼 잘랐는지.
  - GPT: 위치 번호를 입력과 같은 device에 만들었는지, logits에 softmax를 하지 않았는지, 초기 loss가 ln(V) 근처인지, tiny-batch overfit이 되는지.
  - 분류: 같은 문장에 pad 길이만 바꿔도 logits가 같은지, 얼린 파라미터와 학습할 파라미터 수가 의도와 같은지.
  - 실험: 비교하기 전에 seed 흔들림을 먼저 재고, step 수와 학습률 조건을 맞췄는지.
