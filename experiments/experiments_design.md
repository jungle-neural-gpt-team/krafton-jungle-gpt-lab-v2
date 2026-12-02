# EXPERIMENT LOG — 실험 설계

## 0. 핵심 질문
지금 구현 상태(`src/bpe.py`까지)에서 지금 답할 수 있는 실험은 **E1(토크나이저의 `vocab_size`가 토큰 분할 효율·토큰화 비용에 미치는 영향)** 뿐이다. E2~E5는 대상 파일이 미구현이라 후행한다.

- E1: `vocab_size` → 토크나이저 토큰화 효율 (지금 가능)
- E2 `max_length` / E3 `stride` / E4 `embedding_dim` / E5 `batch_size` → 각각 데이터 구성, 모델 메모리·연산, 학습 특성 (후행)

## 1. 실험 목록
| 실험 | 변경 변수 | 목적 | 지금 실행 가능 |
|---|---|---|---|
| E1 | `vocab_size` | 토큰 분할 효율·토큰화 비용 | ✅ |
| E2 | `max_length` | 데이터 구성 | ⏸ dataset.py |
| E3 | `stride` | 데이터 중복·샘플 수 | ⏸ dataset.py |
| E4 | `embedding_dim` | 파라미터·메모리·연산량 | ⏸ model.py |
| E5 | `batch_size` | 처리량·메모리·수렴 | ⏸ train.py |

## 2. 수행 범위
- 지금: E1 (BPE 초기화 코드만 있으면 측정 가능)
- 후행: E2~E5 (dataset.py / model.py / train.py 구현 후)

## 3. 실험 통제 조건
- 변경 대상 파라미터 외 나머지 설정 고정
- 동일 학습·검증 데이터, 시드 고정, 동일 하드웨어/환경
- 1차: 독립변수 하나씩 (데이터 구성·파라미터 수·메모리·처리량)
- 2차: 후보 설정 조합 → Validation Loss·예측 성능으로 최종 판단

## 4. 후행 실험 (E2~E5 — 설계만)
| 실험 | 설계에 필요한 파일 |
|---|---|
| E2 `max_length` | `dataset.py` (`GPTDatasetV1`, `create_dataloader_v1`) + `model.py` (`pos_emb`) |
| E3 `stride` | `dataset.py` (`GPTDatasetV1`) |
| E4 `embedding_dim` | `model.py` (`tok_emb`, `pos_emb`, `FeedForward`, `out_head`) + `n_heads` 고정 |
| E5 `batch_size` | `train.py` (`create_dataloader_v1`) + `configs.py` (`*_TRAIN`) |

## 5. 한계와 다음 단계
- 이 문서는 '무엇을 어떻게 측정할지'의 설계만 담고, 구체적 수치·해석은 `logs/e1_log.md`에 기록한다.
- E2~E5는 `dataset.py`/`model.py`/`train.py` 구현 완료 시점에 이어서 진행한다.
