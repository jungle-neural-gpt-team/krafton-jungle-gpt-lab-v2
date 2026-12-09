# 셀프 어텐션은 언제 쓸모 있어지나?

> **한 문장 결론:** 셀프 어텐션은 ① 지금 토큰만으로 답이 안 나오는 문제에서, ② 숏컷이 지금 토큰을 대신 지켜 주고, ③ 어디를 볼지 배울 만큼 글을 읽었을 때 비로소 쓸모 있어진다.

BPE부터 GPT 사전 학습, 감성 분류 미세 튜닝까지 PyTorch 기본 모듈로 직접 구현했다(테스트 84개 통과). 모든 실험과 근거는 [REPORT.md](REPORT.md)에 있다.

## 0. 질문은 여기서 시작했다

- Light 데이터(NSMC 리뷰 글 10만 자)로 384 · 8 모델(숏컷 있음)을 사전 학습할 때, **어텐션을 아예 빼고 FFN만으로 처음부터 학습해도 다음 토큰 손실이 같았다**(4.71 vs 4.74).
- 그런데 같은 10만 자 모델로 리뷰의 긍정 · 부정을 분류하면, 어텐션 없이 처음부터 학습한 모델은 **59.8%**, 어텐션이 있는 모델은 **76.3%**였다.
- 어텐션이 GPT의 핵심이라는데, 왜 어떤 때는 없어도 되고 어떤 때는 없으면 안 될까? 빼 보면 어텐션이 쓸모없어지는 조건을 하나씩 찾았다.

**비유 (책 읽기)**

| 부품 | 비유 | 하는 일 |
|:--|:--|:--|
| FFN | 지금 글자 하나만 보는 자동완성 | "재"를 치면 "밌"을 띄워 준다. 앞 글자는 안 본다 |
| 셀프 어텐션 | 앞 페이지를 들춰 보는 형광펜 | 지금 글자만으로 안 풀릴 때 앞 단어들을 찾아 가져온다 |
| 숏컷 | 지금 읽는 단어에 짚어 둔 손가락 | 다음 단계로 넘기는 것 = 지금 글자 그대로 + 어텐션이 앞에서 가져온 정보 |
| 사전 학습 글의 양 | 읽은 책의 양 | 형광펜을 어디에 칠할지 배울 만큼 읽었나 |

## 1. 조건 ② 숏컷: 손가락을 안 짚으면, 앞 페이지를 들추는 사이 지금 단어를 놓친다

![숏컷이 없으면 문장 앞부분에서 지금 글자가 묻힌다](experiments/e5_report/e5_2_fig_position.png)

- **실험:** Day 5-2는 FFN도 블록도 없는 작은 모델이다. 지금 글자의 임베딩만 보고 다음 글자를 맞히는 모델에 어텐션 1층을 더해, 숏컷이 있을 때와 없을 때를 비교했다.
- **숏컷이 없으면 지금 글자는 자기에게 준 비율만큼만 남는다.** 어텐션 출력은 앞 글자들(자기 포함)을 비율대로 섞은 평균이다. 자기 비율은 앞 글자가 4~15개일 때 13.9%, 16개를 넘으면 3.5%뿐이었다(숏컷 있으면 11.6%, 2.8%). 지금 글자가 섞여서 흐려진다.
- **그래서 문장 앞부분에서는 앞을 보는 모델이 지금 글자만 보는 모델보다 못 맞혔다**(첫 위치에서 손실 0.77 더 큼). 앞 글자가 10개쯤 쌓여서야 앞질렀다.
- **숏컷을 넣자, 문장 첫 위치(0.08 차이)를 빼면 지금 글자만 보는 모델보다 잘 맞혔다.** 평균 손실: 어텐션 없음 5.40 → 숏컷 없는 어텐션 5.29 → 숏컷 있는 어텐션 5.18.
- **지금 글자가 주인공이고, 어텐션은 앞 글자 정보를 보태는 역할이다.** 2장(큰 모델에서 FFN에 더 기댐)과 같은 이야기다.

## 2. 조건 ① 문제: 다음 글자를 지금 글자만 보고 맞힐 수 있으면 어텐션의 몫은 작다

![어텐션과 FFN이 하는 일](experiments/e8_report/e8_attn_ffn_final.png)

- **다음 토큰 예측은 대부분 단어를 이어 가는 조각이었다.** 어휘 1,000의 BPE가 한국어 단어를 쪼개서 맞힐 토큰의 약 74%가 단어 안쪽이다. 지금 글자 하나로 다음이 떠오르니 FFN의 몫이 크다. 어휘를 3,000으로 키워도 67%로 크게 줄지 않았다. 블록 하나짜리 실험에서 FFN만 있어도 4.943, 어텐션을 더해도 4.959로 같았다(Day 6).

![다음 토큰은 대부분 단어를 이어 가는 조각](experiments/e8_report/e8_word_internal.png)

- **그림 ① 사전 학습 모델(138만 자):** 다 학습된 모델에서 부품 하나를 끄면 다음 토큰 손실이 3.65에서 어텐션 끔 5.18(+1.53), FFN 끔 6.32(+2.67)로 늘었다. 어텐션도 일을 하지만, 다음 토큰을 맞히는 데는 FFN에 더 크게 기댄다. 다만 10만 자에서는 어텐션을 빼고 처음부터 학습해도 손실이 같았다(4.71 vs 4.74). 글이 적을 때는 어텐션의 몫이 사실상 없었다.
- **새 단어의 첫 조각만 따로 보면 어텐션의 몫이 커진다.** 같은 끄기를 맞힐 토큰 종류별로 나누면, 둘 다 껐을 때 늘어난 손실 중 어텐션만 끈 몫이 이어 가는 조각 49%, 새 단어의 첫 조각 71%였다.

![새 단어의 첫 조각에서는 어텐션의 몫이 더 크다](experiments/e8_report/e8_ablation_split.png)

- **그림 ② 미세 튜닝한 분류기(138만 자): 감성 분류는 단서가 멀리 있는 문제다.** 같은 식으로 끄면 정확도가 어텐션 −22.2%p, FFN −19.8%p 떨어졌다. 리뷰를 판정하려면 리뷰 앞쪽의 단서("최악")를 마지막 위치로 모아야 하고, 다른 위치를 보는 부품은 어텐션뿐이라 어텐션의 몫이 조금 더 크다. FFN도 모아 온 단서를 감성 특징으로 바꾸는 단계라 둘 다 필요하다.
- **그림의 "끔"과 0장의 "처음부터 없이"는 다른 실험이다.** 끔은 다 학습된 138만 자 모델을 그대로 두고 시험할 때만 어텐션을 막아, 그 모델이 어텐션에 얼마나 기대는지 잰다. 처음부터 없이는 10만 자에서 어텐션을 막은 채 사전 학습부터 다시 해, FFN만으로 학습하면 어떻게 되는지 잰다(사전 학습 손실은 같았지만, 그 모델을 분류에 미세 튜닝하면 59.8%로 어텐션 있는 모델 76.3%보다 낮았다).

## 3. 조건 ③ 데이터: 글을 충분히 읽어야 무엇을 찾아야 할지 배운다

![학습하면 어텐션이 보는 곳이 어떻게 바뀌나](experiments/e8_report/e8_attention_stages.png)

- **"고르게 본다"는 아직 아무것도 안 배운 상태다.** 10만 자 모델(②)은 무작위 가중치인 학습 전(①)과 그림이 거의 같다. 일부러 넓게 보는 게 아니라, 어디를 볼지 고르지 못해 처음 상태 그대로인 것이다(지금 리뷰 안을 보는 비율도 0.45로 학습 전과 같음). 토큰 8만 개를 6번 읽고 외우기가 시작돼 멈췄고, 어텐션을 빼고 학습해도 손실이 같았다.
- **같은 모델에 글만 14배(138만 자, ③) 읽히자 "쓸모 있는 곳"을 골라 보게 됐다.** 다음 글자를 맞히는 데 쓸모 있는 곳은 바로 앞 글자라서 그 칸이 진해졌다(블록 1 · 헤드 4가 92%). 앞 리뷰는 무시하게 됐다(지금 리뷰 안 0.54~0.83). 글이 많으면 멀리 보는 게 아니라, **답이 있는 곳을 고르게** 된다. 분류기(④)에서는 그곳이 멀리 있는 감성 단어였다.
- **바로 앞이 진한 것은 주로 블록 1이다.** 바로 앞 칸 비율이 블록 1은 0.61이지만 블록 8개 평균은 0.22라, 나머지 블록은 더 앞을 나눠 본다. 리뷰를 128토큰씩 자르는 방식(stride)과는 관계없고, 다음 글자의 단서가 바로 앞에 많아서다. 답이 멀리 있을 때는 4장.
- **미세 튜닝 후 분류기(④)의 마지막 위치는 감성 단어로 모은다.** "…지루하고 최악이었다"에서 지루 · 최 · 악에 약 76%.
- 분류 정확도도 따라 올랐다: **76.3% → 80.2%.** 모델을 22배 키웠을 때는 그대로였고(76.9% → 76.3%), 사전 학습에 한 번도 안 나온 리뷰로 바꿔도 +3.9%p 그대로였다.

## 4. 그럼 답이 바로 앞이 아니라 멀리 앞에 있으면? (합성 데이터)

- **새 단어를 시작할 때는 멀리 앞을 봐야 한다.** 단어를 이어 갈 때(74%)는 바로 앞 조각이 단서다(지루 → 했). 새 단어의 첫 조각(26%)은 다르다. "배우들 연기는 좋은데 스토리가 너무 [?]"에서 바로 앞 `너무`만으로는 재미일지 지루일지 알 수 없고, 4~5칸 앞 `좋은데`(뒤에 반대 내용이 옴)와 2~3칸 앞 `스토리가`(무엇에 대한 평가인지)를 봐야 짐작된다. **어떤 단어가 올지는 앞 글자의 철자가 아니라 앞 내용의 뜻에 달려 있기 때문이다.**

![새 단어의 첫 조각은 더 먼 앞을 봐야 한다](experiments/e8_report/e8_wordstart_example.png)

- **리뷰 모델은?** 138만 자 모델은 새 단어를 시작할 때도 이어 갈 때와 같은 곳을 봤다. 블록 1은 늘 바로 앞(60%), 나머지 블록은 늘 멀리(평균 약 15칸 앞)를 본다. 그림 ①은 블록 1이다.
- **그럼 단서가 반드시 멀리 있으면 그곳을 찾을까?** 리뷰로는 그런 경우만 골라낼 수 없어서, 규칙을 정해 직접 만든 데이터(합성 데이터)로 확인했다. 무작위 글자를 늘어놓고 "d칸 앞 글자를 맞혀라"(d = 1, 4, 16). 글자가 무작위라 바로 앞 글자는 아무 단서도 안 된다.

![어텐션은 답이 있는 칸을 본다](experiments/e8_report/e8_dback.png)

- **결과: 찾는다.** 같은 GPT 코드(차원 64, 블록 2)의 어텐션은 바로 앞이 아니라 정확히 d칸 앞을 봤다(그림 ②, 73 · 79 · 80%). 정답률은 세 경우 모두 100%. 시퀀스 300개로 충분했다(규칙이 하나뿐이라 금방 배운다).
- **어텐션 끔 · FFN 끔:** 같은 끄기를 해 보면 비중이 조건 ①과 정반대다. 어텐션을 끄면 정답률이 찍기 수준으로 떨어지고, FFN을 끄면 조금만 떨어진다. 지금 글자로는 안 풀리는 문제라 앞을 보는 어텐션이 거의 전부를 맡는다.

![합성 데이터에서 어텐션 끔 · FFN 끔](experiments/e8_report/e8_dback_ablation.png)

- **결론:** 어텐션은 바로 앞을 보는 장치가 아니라 **단서가 있는 곳을 찾는 장치**다. 리뷰에서 바로 앞이 진한 건 단서가 대부분 거기 있었기 때문이다.

## 5. 결론

셀프 어텐션은 ① 지금 토큰만으로 답이 안 나오는 문제에서, ② 숏컷이 지금 토큰을 대신 지켜 주고, ③ 어디를 볼지 배울 만큼 글을 읽었을 때 비로소 쓸모 있어진다.

| 조건 | 빼면 | 근거 |
|:--|:--|:--|
| ① 지금 토큰만으로 안 풀리는 문제 | 다음 토큰 예측(10만 자)은 어텐션을 빼고 FFN만으로 학습해도 손실이 같았다 | Day 6, Day 8 |
| ② 숏컷 | 지금 글자가 묻혀, 문장 첫 위치에서 앞을 보는 모델이 지금 글자만 보는 모델보다 손실 0.77 더 큼 | Day 5-2 |
| ③ 충분한 글 | 10만 자 어텐션은 학습 전과 같은 곳을 봤다. 138만 자 어텐션은 쓸모 있는 곳을 더 많이 봤다 | Day 8 |
| 답이 멀리 있으면 | 답이 늘 d칸 앞이면 어텐션은 정확히 그 칸을 봤다(73~80%) | 4장 |

## 6. 아직 모르는 것

- **RNN과는 무엇이 다른가?** RNN은 메모 한 장을 고쳐 쓰며 넘기고, 셀프 어텐션은 앞을 다 펼쳐 놓고 Ctrl+F로 찾는다. 리뷰에서는 비슷했다(블록 없는 한 층, GRU 5.15 vs 숏컷 있는 어텐션 5.18). 리뷰가 짧아(평균 약 30토큰) 앞을 잊을 일이 적었던 것으로 보이지만, 긴 글로는 재지 않았다.
- **답이 멀리 있는 실제 글에서도 그런가?** 4장은 합성 데이터다. 긴 리뷰나 질의응답처럼 단서가 멀리 있는 실제 글에서 어텐션이 그곳을 찾는지는 재지 않았다.
- **어휘가 크면(Basic 3,000) 어텐션의 몫이 커질까?** 단어가 덜 쪼개지면 단서가 바로 앞이 아닌 경우가 늘 것으로 예상하지만, 재지 않았다.
- 같은 리뷰로 학습한 글자 조각 분류기(TF-IDF, 84.5%)는 아직 못 넘었다.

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
