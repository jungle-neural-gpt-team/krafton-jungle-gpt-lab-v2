# 미세 튜닝 기본 실험 전체를 6개씩 동시에 돌린다 (CPU 12코어, 실행 하나당 2코어).
#   python experiments/5_finetuning/run_all.py
# 이미 결과 json이 있는 실행은 건너뛴다.
import os, sys, subprocess, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("FINETUNE_RES", os.path.join(HERE, "results"))
BASIC = os.path.join(HERE, "..", "4_pretraining", "results", "basic", "basic_base_final.pt")

# (이름, seed, 바꾸는 값). 같은 step 수(1만 리뷰 × 3 epoch = 1,875 step)로 맞춘다.
JOBS = [
    # 1) 학습 범위: head만 / 마지막 블록+norm+head / 전체, seed 2개
    ("full", 1, ["scope=full", "save=1"]), ("full", 2, ["scope=full"]),
    ("last", 1, ["save=1"]), ("last", 2, []),
    ("head", 1, ["scope=head"]), ("head", 2, ["scope=head"]),
    # 2) 사전 학습 vs 무작위 시작 (둘 다 전체 학습), 훈련 리뷰 1천 / 5천 / 1만, step 수 같게
    #    무작위 시작의 학습률 5e-4는 search_hparams.py 1단계에서 검증 정확도로 고른 값
    ("random_lr5e-4_n10000", 1, ["scope=full", "init=random", "lr=5e-4"]),
    ("random_lr5e-4_n5000", 1, ["scope=full", "init=random", "lr=5e-4", "n_train=5000", "epochs=6"]),
    ("random_lr5e-4_n1000", 1, ["scope=full", "init=random", "lr=5e-4", "n_train=1000", "epochs=30"]),
    ("pre_n5000", 1, ["scope=full", "n_train=5000", "epochs=6"]),
    ("pre_n1000", 1, ["scope=full", "n_train=1000", "epochs=30"]),
    # 3) 교재 방식 [:, -1, :] (모든 리뷰를 128까지 pad)
    ("book", 1, ["pool=book"]),
    # 4) Basic 기준 모델에서 시작
    ("basicfound", 1, [f"found={BASIC}"]),
]


def go(job):
    name, seed, args = job
    out = os.path.join(RES, f"{name}_s{seed}.json")
    if os.path.exists(out):
        return f"{name}_s{seed} 건너뜀"
    t = time.time()
    with open(os.path.join(RES, f"{name}_s{seed}.log"), "w", encoding="utf-8") as f:
        subprocess.run([sys.executable, os.path.join(HERE, "run.py"), name, str(seed), *args],
                       stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "THREADS": "2", "PYTHONIOENCODING": "utf-8"})
    msg = f"{name}_s{seed} 끝 ({time.time() - t:.0f}s)"
    print(msg, flush=True)
    return msg


if __name__ == "__main__":
    # 오래 걸리는 것(book, full)부터 시작한다
    order = sorted(JOBS, key=lambda j: (j[0] != "book", "full" not in " ".join(j[2]) and j[0] != "full"))
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(go, order))
    print("전부 끝", flush=True)
