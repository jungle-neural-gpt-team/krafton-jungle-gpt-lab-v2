# mini GPT — 바이트부터 감성 분류까지 직접 만든 GPT

> **한 줄 결론:** 분류 정확도를 올린 것은 모델 크기가 아니라 **사전 학습에서 읽은 글의 양**이었다. 글을 14배 읽히자 어텐션이 비로소 "어디를 볼지" 배웠고, test 정확도가 76.3% → 80.2%가 됐다.

BPE 토크나이저부터 어텐션, Transformer 블록, GPT 사전 학습, 감성 분류 미세 튜닝까지 PyTorch 기본 모듈로 직접 구현했다. 전체 테스트 84개 통과. 구현 판단과 모든 실험은 [REPORT.md](REPORT.md)에 있다.

## 1. 무엇을 만들었나?

```mermaid
flowchart LR
    A["리뷰 글"] --> B["BPE<br/>token ID (B, T)"] --> C["토큰 + 위치 임베딩<br/>(B, T, C)"] --> D["Transformer 블록 × 8<br/>어텐션 → FFN<br/>(B, T, C)"]
    D --> E["사전 학습<br/>다음 토큰 (B, T, V)"]
    D --> F["분류<br/>마지막 진짜 토큰 (B, 1)"]
```

- **몸통은 하나, 갈래는 둘이다.** 같은 몸통으로 다음 토큰을 맞히게 사전 학습한 뒤, 출력층만 바꿔 리뷰의 긍정 · 부정을 맞히게 미세 튜닝했다.
- 최종 모델: 어휘 1,000 · 차원 384 · 블록 8 · 헤드 4 (1,500만 파라미터), 사전 학습 글 138만 자, 분류 리뷰 2만 4천 개.

## 2. 무엇이 분류 정확도를 올렸나?

![무엇이 분류 정확도를 올렸나](experiments/e8_report/e8_overview.png)

- **모델만 22배 키움:** 76.9% → 76.3%, 그대로.
- **사전 학습 글만 7% → 100% (10만 → 138만 자):** 76.3% → **80.2%**. 사전 학습에 한 번도 안 나온 리뷰로 바꿔도 +3.9%p 그대로라, 리뷰를 미리 읽어서가 아니다.
- **과제 설정에서 하나씩 되돌리면:** 리뷰 4천 개 −4.7%p, 마지막 블록만 학습 −2.8%p, CE · 클리핑 없음 0. lr · dropout도 val loss 바닥을 못 바꿨다.

## 3. 왜 글의 양이었나? 어텐션이 보는 곳이 달라졌다

![학습하면 어텐션이 보는 곳이 어떻게 바뀌나](experiments/e8_report/e8_attention_stages.png)

- **10만 자(②)는 학습 전(①)과 같다.** 어텐션이 어디를 볼지 못 배웠다. 그래서 어텐션 없이 학습해도 다음 토큰 손실이 같았다(4.71 vs 4.74).
- **138만 자(③)에서야 바로 앞 글자를 본다.** 맞힐 토큰의 72%가 단어 안쪽("재" → "밌")이라 바로 앞 조각이 가장 쓸모 있다. 앞 리뷰는 무시한다(지금 리뷰 안 0.45 → 최대 0.83).
- **분류기(④)의 마지막 위치는 감성 단어로 모은다.** "좋은데 … 지루 · 최악"에서 뒤쪽 결론에 76%. 이중 부정("재미없지는 않았다")은 단어는 다 보고도 틀렸다.

## 4. 어텐션과 FFN은 각각 무엇을 하나?

![어텐션과 FFN이 하는 일](experiments/e8_report/e8_attn_ffn_final.png)

- **다음 토큰 예측:** FFN이 대부분 한다. 지금 토큰만 보고 다음 조각을 떠올리면 풀리는 문제가 많다.
- **리뷰 분류:** 둘 다 필요하다. 어텐션은 리뷰 앞쪽의 단서를 마지막 위치로 모으고(끄면 −22.2%p), FFN은 그 단서를 감성 특징으로 바꾼다(끄면 −19.8%p).

## 5. 설정과 근거

설정 하나하나를 "왜 이 값인가"라는 질문으로 세우고, 한 번에 하나만 바꾸는 실험으로 정했다.

| 설정 | 값 | 근거 | PR |
|:--|:--|:--|:--|
| 어휘 | 1,000 | 300 → 1,000에서 리뷰당 토큰 −52%. 글 20배는 효과가 작음 | #8 |
| 입력 길이 | 128 | 리뷰 99.4%가 안 잘리는 가장 작은 값 | #8 |
| 숏컷 | 필수 | 없으면 지금 토큰이 어텐션에 섞여 흐려져 문장 앞에서 손실 +0.77 | #19 · #20 |
| 헤드 | 4 | 리뷰 데이터에서는 헤드 수가 손실을 바꾸지 않음. 4가 빠름 | #20 |
| 비교 기준 | 최저 val loss · 조기 종료 | 같은 step에서 끊으면 순위가 뒤집힘 | #26 |
| 모델 | 384 · 8 | 블록 8 · 차원 384에서 효과가 멈춤. 138만 자에서도 512 · 8과 같음 | #26 |
| 사전 학습 글 | 138만 자 | 모델을 키워도 그대로라 글이 모자란다는 가설 → 80.2% | Day 8 |
| 미세 튜닝 | 전체 · 리뷰 2만 4천 | 마지막 블록만 −2.8%p, 리뷰 4천 개 −4.7%p | Day 8 |

## 6. 남은 질문

- 같은 리뷰로 학습한 글자 조각 분류기(TF-IDF, 84.5%)는 아직 못 넘었다. 사전 학습 글을 더 늘리면(분류 train 전체 약 500만 자) 넘을까?
- 부정어 · 반문 리뷰(76%대)는 글을 늘려도 가장 약했다. 두 부정을 조합하는 것은 무엇으로 배울까?

## 실행

| 무엇 | 명령 |
|:--|:--|
| 전체 테스트와 개념 질문 | `python tools/selfcheck.py --all` |
| 노트북 | `gpt-lab.ipynb` |
| 실험 보고서 | `experiments/e*_report/` (Day별) |
| 구현 판단과 검증 | [REPORT.md](REPORT.md) |

환경 설치와 과제 안내(원본)는 아래에 그대로 두었다.

---

## 과제 안내 (원본) — mini GPT LLM 구현

PyTorch 기본 모듈로 작은 GPT 계열 언어 모델을 구현하며 대규모 언어 모델(LLM)의 기본 개념과 동작 원리를 이해하는 교육용 과제입니다.

목표는 자연스러운 문장 생성이나 분류 정확도 경쟁이 아닙니다. 다음 흐름을 코드와 실험으로 연결하고, 각 구성 요소가 왜 필요한지 설명하는 것이 목표입니다.

```text
text -> BPE token -> next-token Dataset -> embedding
     -> causal self-attention -> TransformerBlock x N -> logits -> loss / generation
     -> out_head 교체 -> 마지막 non-pad 위치 -> 감성 분류
```

세부 과제 안내는 함께 배포된 과제 문서 「과제 - GPT LLM 구현」을 먼저 읽으세요.

## 빠른 시작

```bash
conda create -n gpt-lab python=3.12 -y
conda activate gpt-lab
pip install -r requirements.txt
python download_data.py

python tools/selfcheck.py --day 1
```

Day 1은 코드 없이 LLM과 GPT의 기본 개념을 공부하는 날입니다. TODO 구현은 Day 2의 BPE부터 시작합니다. 처음에는 전체 테스트가 실패하는 것이 정상입니다. 현재 Day의 TODO를 직접 구현하고 해당 테스트부터 통과시키세요.

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.

### Mac

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html)를 설치합니다. Apple Silicon은 `arm64`, Intel Mac은 `x86_64` 설치 파일을 선택합니다.
2. 터미널을 새로 열고 위 "빠른 시작" 명령을 순서대로 실행합니다.

### Windows

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html) Windows 설치 파일을 설치합니다.
2. 시작 메뉴에서 **Anaconda Prompt (miniconda3)** 를 열고 프로젝트 폴더로 이동합니다.
   ```bat
   cd C:\path\to\gpt-lab-v2
   ```
3. 위 "빠른 시작" 명령을 순서대로 실행합니다. PowerShell에서 `conda activate`가 동작하지 않으면 `conda init powershell` 실행 후 터미널을 다시 엽니다.

### Colab

모델 학습에는 GPU 런타임을 권장합니다. `gpt-lab.ipynb`를 Colab에서 열고 **런타임 -> 런타임 유형 변경**에서 GPU를 선택한 뒤 맨 위 환경설정 셀을 실행하면 저장소 URL과 GitHub token을 묻습니다. 저장소 URL은 `https://github.com/USERNAME/gpt-lab-v2`처럼 입력하고, 공개 저장소라면 token 입력란에서 Enter를 누릅니다.

### 데이터

`python download_data.py`가 NSMC 원본을 내려받아 다음 파일을 `data/`에 만듭니다. 노트북은 파일이 없으면 자동으로 실행합니다. 생성된 데이터와 checkpoint는 `.gitignore`에 포함되어 있으므로 commit하지 않습니다.

| 파일 | 용도 |
| --- | --- |
| `data/nsmc_lm_train.txt`, `data/nsmc_lm_val.txt` | next-token 사전 학습 텍스트 |
| `data/nsmc_sentiment_{train,val,test}.jsonl` | 감성 분류 데이터 |
| `data/nsmc_bpe_vocab_smoke.json`, `data/nsmc_bpe_vocab_light.json` | 제공 BPE vocabulary |

## 직접 구현하는 범위

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 2 | `src/bpe.py` | `get_pair_counts`, `merge_pair`, `BPETokenizer.train`의 병합 루프 |
| 3 | `src/dataset.py` | `GPTDatasetV1.__init__`의 슬라이딩 윈도 루프 |
| 4 | `src/attention_practice.py` | `scaled_dot_product_attention` (Day 5에서 재사용) |
| 5 | `src/attention.py` | `MultiHeadAttention.forward` |
| 6 | `src/model.py` | `LayerNorm.forward`, `FeedForward.__init__`의 `self.layers`, `TransformerBlock.forward` |
| 7 | `src/model.py` | `GPTModel.forward`, `generate_text_simple` |
| 7 | `src/train.py` | `calc_loss_batch` |
| 8 | `src/finetune.py` | `prepare_for_classification`, `last_token_logits` |

이름과 구조는 교재 코드(`GPTDatasetV1`, `MultiHeadAttention`, `GPTModel`, `train_model_simple`, `train_classifier_simple` 등)를 따릅니다. BPE의 특수 token·encode·decode·save·load, `create_dataloader_v1`, 각 모듈의 생성자, GELU, `train_model_simple`·평가·checkpoint·sampling(`src/train.py`), 감성 데이터셋과 `train_classifier_simple`(`src/finetune.py`), 실행 규모별 설정(`src/configs.py`)은 제공됩니다. 제공 코드를 다시 작성할 필요는 없지만 핵심 함수가 어디서 호출되는지는 읽어야 합니다.

TODO의 docstring에는 입력·출력 shape, 지켜야 할 조건, 자주 하는 실수가 있습니다. 그것만으로 막히면 `HINTS.md`의 힌트를 1단계부터 하나씩 여세요. 몇 단계 힌트를 사용했는지 `REPORT.md`의 "참고와 AI 사용"에 기록합니다.

## Day별 진행

Day는 학습 순서를 구분하는 이름입니다. 현재 Day의 테스트와 개념 질문을 확인했다면 날짜를 기다리지 말고 다음 Day로 진행하세요.

각 Day의 TODO를 작성하기 전에 교재 『밑바닥부터 만들면서 배우는 LLM』의 해당 범위를 먼저 읽습니다. 읽을 범위와 교재와 다른 점은 과제 문서의 각 Day 절에 있습니다.

| Day | 주제 | 먼저 읽을 교재 | 확인 명령 |
| ---: | --- | --- | --- |
| 1 | LLM과 GPT 기본 개념 (코드 없음) | 1장 전체(1.1~1.8) | `python tools/selfcheck.py --day 1` |
| 2 | byte-level BPE | 2.1~2.5 | `python tools/selfcheck.py --day 2` |
| 3 | Next-token Dataset과 Embedding | 2.6~2.8 | `python tools/selfcheck.py --day 3` |
| 4 | Single-head Attention | 3.1~3.4, 3.5.1 | `python tools/selfcheck.py --day 4` |
| 5 | Causal Multi-Head Attention | 3.5.2~3.5.3, 3.6 | `python tools/selfcheck.py --day 5` |
| 6 | LayerNorm, FeedForward, TransformerBlock | 4.1~4.5 | `python tools/selfcheck.py --day 6` |
| 7 | GPTModel, loss, greedy generation, Smoke 실행 | 4.6~4.7, 5.1.1~5.1.3, 5.2, 5.4 | `python tools/selfcheck.py --day 7 --trace` |
| 8 | 감성 분류 head, Light 실행, 여건에 따른 Basic 확장 | 6.1~6.3, 6.5~6.7 | `python tools/selfcheck.py --day 8` |

Day 1의 교재 1장 읽기 안내와 참고 자료(영상, 인터랙티브 시각화, 한국어 자료)는 과제 문서 7.1절에 있습니다. 모든 Day를 마치면 `python tools/selfcheck.py --all`로 전체 테스트를 확인하고 `REPORT.md`를 완성합니다.

실행 규모는 Unit -> Smoke -> Light -> Basic 순서로 넓힙니다. 설정은 `src/configs.py`에 있으며, tokenizer와 모델의 vocabulary 크기가 같은지 `assert_vocab_match`로 확인합니다.

| 규모 | 데이터·설정 | 진행 기준 |
| --- | --- | --- |
| Smoke | 5천 자, vocab 300, context 32 | 반드시 실행 |
| Light | 10만 자, vocab 1000, context 64 | Smoke 통과 후 이어서 실행 |
| Basic | 사전 학습 텍스트 전체(약 140만 자), vocab 3000, context 128 | 여건이 허락하는 범위까지 실행 |

## AI 활용

AI는 개념 이해, PyTorch API 확인, 자신이 작성한 코드의 오류 메시지 해석에 사용할 수 있습니다. TODO 함수 전체 구현이나 테스트 정답 코드를 생성해 붙여 넣는 용도로 사용하지 않습니다. 받은 설명은 작은 tensor, 테스트, PyTorch 공식 동작 중 하나로 직접 검증하고 `REPORT.md`에 기록합니다.

## 완료 기준

```bash
python tools/selfcheck.py --all
```

- 직접 구현 대상 TODO 완성과 전체 테스트 통과
- Smoke 실행 후 Light, 가능한 범위의 Basic 실행과 결과 기록
- BPE, embedding, causal self-attention, TransformerBlock, next-token loss, autoregressive generation, classification의 역할을 코드 없이 설명
- `REPORT.md`와 AI·참고 기록 작성

자연스러운 생성 결과, 높은 분류 정확도, 하이퍼파라미터 탐색 결과는 완료 기준이 아닙니다.
