# 셀프 어텐션은 언제 쓸모 있어지나?

> **한 문장 결론:** 셀프 어텐션은 단서가 멀리 있는 문제에서 꼭 필요한 부품이다. 다만 지금 토큰만으로 답이 나오는 문제이거나, 숏컷이 없거나, 사전 학습 글이 적으면 그 쓸모가 거의 사라진다.

BPE부터 GPT 사전 학습, 감성 분류 미세 튜닝까지 PyTorch 기본 모듈로 직접 구현했고, 과제가 준 테스트 84개를 통과했다. 모든 실험과 근거는 [REPORT.md](REPORT.md)에 있다.

## 최종 모델 설정과 성능

사전 학습(파운데이션 모델)

| 항목 | 값 |
|:--|:--|
| 어휘 크기 / context 길이 | 1,000 (BPE) / 128 |
| 임베딩 차원 / 헤드 수 / 블록 수 | 384 / 4 / 8 (헤드당 96차원, 파라미터 약 1,500만 개) |
| 사전 학습 글 | 사전 학습 파일 전체 138만 자 (과제 기본은 10만 자) |
| batch / 학습률 / weight decay / 기울기 클리핑 / dropout | 8 / 3e-4 / 0.1 / 1.0 / 0.1 |
| 학습 종료 | 조기 종료. 100 step마다 val loss를 재고, 10번 연속 낮아지지 않으면 멈춘 뒤 가장 낮았던 상태를 저장 |
| val loss | 3.632 |

감성 분류(미세 튜닝)

| 항목 | 값 |
|:--|:--|
| 학습 범위 / 분류에 쓰는 위치 | 모델 전체 / pad가 아닌 마지막 토큰 |
| 출력 / 손실 함수 | 출력 1개 / BCE |
| batch / 학습률 / epoch | 64 / 1e-4 / 5 |
| 리뷰 수 (train / val / test) | 24,000 / 6,000 / 10,000 |
| test 정확도 | **80.2%** (seed 3개 평균, 79.9~80.6%, 과제 기본 설정은 65.0%) |

## 1. 질문의 시작: 어텐션을 빼도 다음 토큰 손실이 같았다

- 과제 기본 크기의 사전 학습 글(리뷰 10만 자)로 두 모델을 학습했다. 하나는 보통 GPT이고, 다른 하나는 모든 블록에서 어텐션을 빼고 FFN만 남긴 채 처음부터 학습한 모델이다. 다음 토큰 손실은 어텐션이 있는 모델이 4.741, 없는 모델이 4.709로 거의 같았다.
- 교재 부록에서 본 논문도 FFN이 생각보다 큰 일을 한다고 말한다. FFN은 "이런 패턴이 오면 다음은 이 단어" 같은 짝을 가중치에 저장해 두고 꺼내 쓰는 기억 장치처럼 동작한다는 내용이다([Geva 외, 2021](https://arxiv.org/abs/2012.14913)).
- 그런데 두 모델을 리뷰 감성 분류에 똑같이 미세 튜닝하자, 어텐션이 있는 모델은 76.3%, 없는 모델은 59.8%를 맞혔다. **어텐션이 없으면 분류를 거의 못 했다.** 긍정과 부정을 가르는 단서("최악" 같은 단어)는 리뷰 앞쪽에 있는데, 판정은 마지막 토큰 위치에서 한다. 다른 위치의 정보를 마지막 위치로 옮겨 오는 부품은 어텐션뿐이다.
- 그래서 물었다. 어텐션은 언제 쓸모없어지고, 언제 쓸모 있어지나? 실험에서 세 가지 조건이 나왔다.

## 2. 문제 조건: 다음 토큰 예측은 대부분 지금 토큰만으로 풀린다

![다음 토큰은 대부분 단어를 이어 가는 조각](experiments/e8_report/e8_word_internal.png)

- 어휘 1,000의 BPE는 한국어 단어를 여러 조각으로 쪼갠다. 다음 토큰으로 맞혀야 하는 조각을 세어 보면, 약 74%는 단어를 이어 가는 조각(조사나 어미처럼 단어의 첫 조각이 아닌 것)이고 26%만 새 단어의 첫 조각이었다. 어휘를 3,000으로 키워도 이어 가는 조각은 67%로 크게 줄지 않았다.
- 단어를 이어 가는 조각은 지금 토큰만 보면 거의 맞힐 수 있다. `지루`를 보면 다음은 `했`이다. 지금 토큰의 벡터 하나로 다음 토큰을 떠올리는 일은 FFN이 한다. 이 경우 어텐션은 할 일이 적다.

![어텐션과 FFN을 끄면 얼마나 나빠지나](experiments/e8_report/e8_attn_ffn_final.png)

- 다 학습한 모델(사전 학습 글 138만 자)에서 시험할 때만 부품 하나를 막아 봤다. 어텐션을 막을 때는 모든 블록의 어텐션이 자기 자신만 보게 했고, FFN을 막을 때는 FFN의 출력을 0으로 만들었다. 이렇게 하면 다 학습한 모델이 그 부품에 얼마나 기대는지 알 수 있다.
- 왼쪽 그림(사전 학습 모델)에서 다음 토큰 손실은 3.65였다. 어텐션만 막으면 5.18로 1.53 늘었고, FFN만 막으면 6.32로 2.67 늘었다. 어텐션도 일을 하지만, 다음 토큰을 맞히는 데는 FFN에 더 크게 기댄다. 3.65는 검증 글의 앞부분으로 잰 값이라 val loss 3.632와 조금 다르다.
- 오른쪽 그림(미세 튜닝한 분류기)에서는 정확도가 80.3%였다. 어텐션만 막으면 22.2%p, FFN만 막으면 19.8%p 떨어졌다. 감성 분류에서는 어텐션과 FFN이 비슷하게 중요했다. 어텐션이 리뷰 앞쪽의 단서를 마지막 위치로 모아 오고, FFN이 모아 온 단서를 긍정과 부정을 가르는 특징으로 바꾼다.

## 3. 숏컷 조건: 숏컷이 없으면 어텐션이 지금 토큰의 정보를 흐린다

![숏컷이 없으면 문장 앞부분에서 지금 토큰이 묻힌다](experiments/e5_report/e5_2_fig_position.png)

- 이 실험에서는 FFN도 트랜스포머 블록도 없는 작은 모델을 썼다. 지금 토큰의 임베딩만 보고 다음 토큰을 맞히는 모델에 어텐션 1층을 더하고, 숏컷이 있을 때와 없을 때를 비교했다.
- 어텐션의 출력은 앞 토큰들(지금 토큰 자신 포함)의 값을 가중치대로 섞은 평균이다. 숏컷이 없으면 지금 토큰의 정보는 어텐션이 자기 자신에게 준 가중치만큼만 남는다. 그 가중치는 앞 토큰이 4~15개일 때 13.9%였고, 16개를 넘으면 3.5%뿐이었다. 지금 토큰이 앞 토큰들 사이에 섞여 흐려진 것이다.
- 그래서 숏컷이 없으면 문장 앞부분에서 앞을 보는 모델이 지금 토큰만 보는 모델보다 못 맞혔다. 첫 위치에서 손실이 0.77 더 컸고, 앞 토큰이 10개쯤 쌓여서야 앞질렀다.
- 숏컷을 넣으면 지금 토큰이 섞이지 않고 그대로 다음 층으로 넘어간다. 그래서 어텐션은 자기 자신을 덜 봐도 됐다(같은 구간에서 11.6%, 2.8%). 이 모델은 첫 위치에서만 0.08 뒤졌고, 그 뒤로는 지금 토큰만 보는 모델보다 잘 맞혔다.
- 평균 손실은 어텐션이 없는 모델이 5.40, 숏컷 없이 어텐션만 더한 모델이 5.29, 숏컷까지 더한 모델이 5.18이었다(seed 3개 평균).

## 4. 데이터 조건: 사전 학습 글이 적으면 어디를 볼지 배우지 못한다

![학습하면 어텐션이 보는 곳이 어떻게 바뀌나](experiments/e8_report/e8_attention_stages.png)

- 그림의 한 줄은 그 토큰이 앞 토큰들에 준 가중치이고, 한 줄을 더하면 100%다. 진한 칸일수록 그 토큰의 정보를 많이 가져왔다는 뜻이다.
- 학습 전 모델은 어디를 볼지 고르지 못해, 볼 수 있는 앞 토큰 모두에 비슷한 가중치를 준다. 위쪽 줄과 맨 왼쪽 칸이 진한 것은 볼 칸이 적거나 첫 토큰이기 때문이다.
- 10만 자로 사전 학습한 모델은 학습 전과 그림이 거의 같다. 지금 읽는 리뷰 안의 토큰에 준 가중치도 45%로 학습 전과 같았다. 사전 학습은 토큰 8만 개를 6번 읽은 뒤 과적합이 시작돼 조기 종료로 멈췄고, 그사이 어텐션은 어디를 볼지 배우지 못했다. 그래서 어텐션을 빼고 학습해도 손실이 같았다.
- 같은 모델에 글만 14배(138만 자) 읽히자 **쓸모 있는 곳을 골라 보게 됐다.** 다음 토큰을 맞히는 데 쓸모 있는 곳은 지금 토큰의 바로 앞 토큰이라 그 칸이 진해졌다. 블록 1의 4번 헤드는 가중치의 92%를 바로 앞 토큰에 줬다. 지금 읽는 리뷰 안의 토큰에 준 가중치도 54~83%로 늘어, 앞 리뷰는 덜 보게 됐다.
- 바로 앞 토큰은 지금 토큰이 어떤 단어의 일부인지 분명하게 해 준다. 도움은 되지만, 손실을 줄이는 몫은 FFN보다 작았다. 바로 앞을 진하게 보는 것은 주로 블록 1이다. 블록 1은 가중치의 61%를 바로 앞 토큰에 줬지만, 블록 8개 평균은 22%였다.
- 미세 튜닝한 분류기는 마지막 위치에서 감성 단어를 모아 본다. "…지루하고 최악이었다"에서 마지막 위치는 `지루`, `최`, `악` 세 토큰에 가중치를 합쳐 약 76% 줬다.
- 분류 정확도도 76.3%에서 80.2%로 올랐다. 모델만 22배 키웠을 때(임베딩 128, 블록 2에서 임베딩 384, 블록 8로)는 76.9%에서 76.3%로 오르지 않았다. 사전 학습에 한 번도 나오지 않은 리뷰로 시험해도 3.9%p 차이가 그대로였다.

## 5. 세 조건이 풀리면: 어텐션은 단서가 있는 곳을 찾아간다

- 새 단어의 첫 조각(26%)을 맞히려면 지금 토큰과 더 먼 앞을 함께 봐야 하는 경우가 많다. "배우들 연기는 좋은데 스토리가 너무 [?]"에서 지금 토큰 `너무`만으로는 다음이 재미인지 지루인지 알 수 없다. 2~3칸 앞의 `스토리가`(무엇에 대한 평가인지)와 4~5칸 앞의 `좋은데`(뒤에 반대 내용이 옴)를 봐야 `지루`를 짐작할 수 있다. 지금 토큰 `너무`는 숏컷이 그대로 넘기고, 먼 앞의 단서는 어텐션이 가져온다.

![새 단어의 첫 조각은 더 먼 앞을 봐야 한다](experiments/e8_report/e8_wordstart_example.png)

- 리뷰에서는 이런 경우만 따로 골라낼 수 없어서, 규칙을 정해 직접 만든 데이터(합성 데이터)로 확인했다. 무작위 토큰(16종) 64개를 늘어놓고 "d칸 앞 토큰을 맞혀라"를 시켰다. 토큰이 무작위라 바로 앞 토큰은 아무 단서도 되지 않는다. 같은 GPT 코드로 임베딩 64, 헤드 4, 블록 2인 모델을 시퀀스 300개로 학습했다.

![어텐션은 답이 있는 칸을 본다](experiments/e8_report/e8_dback.png)

- 정답률은 d가 1, 4, 16일 때 모두 100%였다. d칸 앞 토큰에 준 가중치는 d가 1일 때 73%, 4일 때 79%, 16일 때 80%였다. 어텐션은 답이 있는 칸을 정확히 찾았다. 시퀀스 300개로 충분했던 것은 규칙이 하나뿐이라 금방 배운 것으로 보인다.
- 같은 방식으로 부품을 막아 보면 리뷰의 다음 토큰 예측과 반대다. 답이 16칸 앞일 때 어텐션을 막으면 정답률이 100%에서 6.2%로 떨어져 찍기(16개 중 하나, 6.3%)와 같아졌고, FFN을 막으면 91.9%로 8.1%p만 떨어졌다.

![합성 데이터에서 어텐션과 FFN을 막으면](experiments/e8_report/e8_dback_ablation.png)

- **어텐션은 단서가 있는 곳을 찾는 장치다.** 리뷰에서 바로 앞이 진했던 것은 다음 토큰의 단서가 대부분 거기 있었기 때문이다.

## 6. 정리

세 조건 중 하나라도 맞지 않으면 어텐션의 쓸모가 거의 사라졌다.

| 조건 | 조건이 맞지 않을 때 | 근거 |
|:--|:--|:--|
| 문제 조건: 지금 토큰만으로 안 풀리는 문제 | 다음 토큰 예측(10만 자)은 어텐션을 빼고 학습해도 손실이 같았다 (4.709 vs 4.741) | [REPORT](REPORT.md) |
| 숏컷 조건: 지금 토큰을 그대로 넘기는 숏컷 | 숏컷 없이 어텐션을 더하면 문장 첫 위치에서 손실이 0.77 더 컸다 | [REPORT](REPORT.md) |
| 데이터 조건: 어디를 볼지 배울 만큼의 글 | 10만 자로 학습한 어텐션은 학습 전과 같은 곳을 봤다. 138만 자에서는 쓸모 있는 곳을 골라 봤다 | [REPORT](REPORT.md) |

세 조건이 풀린 합성 데이터에서는 어텐션이 답이 있는 칸을 정확히 찾았고, 어텐션을 막으면 찍기 수준이 됐다.

## 7. 아직 모르는 것

- RNN과는 언제 차이가 날까? RNN은 글을 앞에서부터 토큰 하나씩 읽으며 은닉 상태라는 벡터 하나를 계속 고쳐 쓴다. 셀프 어텐션은 앞 토큰을 모두 따로 둔 채 필요한 토큰을 골라 가져온다. 3장과 같은 작은 모델에서 어텐션 자리에 GRU(게이트로 은닉 상태를 얼마나 잊고 남길지 정하는 RNN)를 넣으면 평균 손실이 5.15로, 숏컷 있는 어텐션(5.18)과 비슷했다. 기억할 것이 많은 합성 문제(키-값 짝 8개 중 물어본 키의 값 찾기)에서는 GRU가 17~19%, 트랜스포머 블록이 100%로 크게 차이 났다([REPORT](REPORT.md)). 리뷰는 짧아서(평균 약 30토큰) 차이가 드러나지 않은 것으로 보이지만, 긴 실제 글로는 재지 않았다.
- 단서가 멀리 있는 실제 글에서도 그럴까? 합성 데이터로만 확인했다. 긴 리뷰나 질의응답처럼 단서가 멀리 있는 실제 글에서 어텐션이 그곳을 찾는지는 재지 않았다.
- 어휘가 크면(3,000) 어텐션의 몫이 커질까? 단어가 덜 쪼개지면 단서가 멀리 있는 경우가 늘 것으로 예상하지만, 재지 않았다.
- 글자 조각이 몇 번 나왔는지만 세는 단순한 분류기(TF-IDF와 로지스틱 회귀, 같은 리뷰 24,000개로 학습)는 84.5%였다. 순서를 보지 않는데도 우리 모델보다 높아서, 사전 학습 글을 더 늘려 문맥을 더 배우게 하는 것이 다음 과제다.

## 더 읽을거리

본문의 개념이 처음 나온 논문이다. 앞의 다섯 편은 교재 부록 B에 소개된 논문이다.

- Vaswani et al. (2017). Attention Is All You Need. https://arxiv.org/abs/1706.03762
- Bahdanau, Cho, Bengio (2014). Neural Machine Translation by Jointly Learning to Align and Translate. https://arxiv.org/abs/1409.0473
- He et al. (2016). Deep Residual Learning for Image Recognition. https://arxiv.org/abs/1512.03385
- Cho et al. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. https://arxiv.org/abs/1406.1078
- Radford et al. (2019). Language Models are Unsupervised Multitask Learners (GPT-2 기술 보고서).
- Geva et al. (2021). Transformer Feed-Forward Layers Are Key-Value Memories. https://arxiv.org/abs/2012.14913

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
