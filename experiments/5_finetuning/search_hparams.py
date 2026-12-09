# 미세 튜닝 하이퍼파라미터 탐색. 단계마다 앞 단계에서 val 정확도가 가장 좋았던 값을 고정하고 다음 값을 바꾼다.
#   python experiments/5_finetuning/search_hparams.py 1                       # 1단계: 학습률 × 학습 범위
#   python experiments/5_finetuning/search_hparams.py 2                       # 2단계: 1단계 최고(전체, lr 5e-5)에서 블록 수, dropout, batch, weight decay
# 고르는 기준은 val 정확도다. test 정확도는 마지막에 확인만 한다 (test로 고르면 test가 val이 되어 버림).
import os, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_all import go


def stage1():
    """1단계: 학습 범위 × 학습률. 검증 정확도가 꺾이는 학습률이 보일 때까지 키운다
    (head만은 1e-3, 마지막 블록+norm+head는 5e-3까지)."""
    extra = {"head": ("1e-3",), "last": ("1e-3", "2e-3", "5e-3"), "full": ()}
    jobs = []
    for scope in ("head", "last", "full"):
        for lr in ("1e-5", "2e-4", "5e-4") + extra[scope]:              # 5e-5는 기본 실험에 이미 있음
            jobs.append((f"hp_{scope}_lr{lr}", 1, [f"scope={scope}", f"lr={lr}"]))
    # 무작위 시작 모델은 더 큰 학습률이 맞을 수 있으므로 같이 본다 (리뷰 1만 개, 전체 학습)
    for lr in ("5e-5", "2e-4", "1e-3"):                              # 5e-4는 run_all.py에 있음
        jobs.append((f"random_lr{lr}_n10000", 1, ["scope=full", "init=random", f"lr={lr}"]))
    return jobs


def stage2():
    """2단계: 1단계 최고(전체 학습, lr 5e-5)에서 한 가지씩 바꾼다. 기준 seed 1, 2는 run_all.py의 full_s1, full_s2."""
    F = ["scope=full"]
    jobs = [("hp2_full_last2", 1, ["scope=last2"])]                 # 학습 범위를 블록 2개로 (scope만 바꿈)
    for k, vals in [("drop", ("0.0", "0.2", "0.4")), ("batch", ("8", "32")), ("wd", ("0.0", "0.01"))]:
        for v in vals:
            jobs.append((f"hp2_full_{k}{v}", 1, F + [f"{k}={v}"]))
    jobs.append(("hp2_full_batch8", 2, F + ["batch=8", "save=1"]))   # 가장 좋았던 batch 8을 seed 2로 확인, 최종 모델 저장
    return jobs


if __name__ == "__main__":
    jobs = stage1() if sys.argv[1] == "1" else stage2()
    jobs.sort(key=lambda j: "full" not in " ".join(j[2]) and "epochs8" not in j[0])   # 오래 걸리는 것부터
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(go, jobs))
    print("전부 끝", flush=True)
