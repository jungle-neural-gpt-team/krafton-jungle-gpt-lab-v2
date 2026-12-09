# Light 설정 사전 학습 실험 실행기: 학습 조건을 6개씩 동시에 돌린다 (조건 하나당 CPU 2코어).
#   python experiments/4_pretraining/run_light.py phase1   # E5: context 64 vs 128 → 기준 context 결정
#   python experiments/4_pretraining/run_light.py phase2   # 나머지 실험 (기준 context는 phase1 결과)
#   python experiments/4_pretraining/run_light.py timing   # 설정별 1 step 시간 (혼자 실행해서 잰다)
import sys, os, json, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
from pretrain_common import BASE, RES, run_job, run_resume_job, get_tokens, load

WORKERS = 6


def phase1_jobs():
    return [("e5_T64", {"T": 64, "save_states": True}),
            ("e5_T128", {"T": 128, "save_states": True})]


def chosen_T():
    a, b = load("e5_T64")["val"][-1], load("e5_T128")["val"][-1]
    return 64 if a <= b else 128


def phase2_jobs(T):
    s5 = None   # 같은 token 수로 맞출 때 쓰는 기준 step 수는 run_job 안에서 epoch로 계산된다
    J = [
        # 오래 걸리는 조건을 먼저 넣는다
        ("e2_epochs20", {"T": T, "epochs": 20}),
        ("s_resume", {"T": T, "_resume": True}),
        # 우연한 차이 확인: seed만 바꿈
        ("seed_456", {"T": T, "seed": 456}),
        ("seed_789", {"T": T, "seed": 789}),
        # E1 규모: Smoke(vocab 300, context 32). Light(vocab 1000, context 64)는 e5_T64
        ("e1_smoke", {"scale": "smoke", "T": 32}),
        # E6 stride: 같은 step 수(=같은 학습 token 수)로 비교
        ("e6_stride_half", {"T": T, "stride": T // 2, "_same_steps": True}),
        ("e6_stride_quarter", {"T": T, "stride": T // 4, "_same_steps": True}),
        # E7 emb_dim
        ("e7_emb64", {"T": T, "emb": 64}),
        ("e7_emb192", {"T": T, "emb": 192}),
        # E8 batch: 5 epoch = 같은 학습 token 수, step은 절반
        ("e8_batch16", {"T": T, "B": 16}),
        # B2 드롭아웃: 학습 텍스트를 일부러 적게(약 2만 자 = 16,000 token), 30 epoch
        ("b2_small_drop0", {"T": T, "drop": 0.0, "train_tokens": 16000, "epochs": 30}),
        ("b2_small_drop01", {"T": T, "drop": 0.1, "train_tokens": 16000, "epochs": 30}),
        # 드롭아웃 그리드 서치 (10만 자, 0.1은 기준 설정)
        ("grid_drop0", {"T": T, "drop": 0.0}),
        ("grid_drop02", {"T": T, "drop": 0.2}),
        ("grid_drop03", {"T": T, "drop": 0.3}),
        # C 코잘 마스크 끄기
        ("c_nomask", {"T": T, "causal": False}),
        # H 헤드 수
        ("h_heads1", {"T": T, "heads": 1}),
        ("h_heads2", {"T": T, "heads": 2}),
        # W 가중치 묶기
        ("w_tied", {"T": T, "tie": True}),
        # L 학습률
        ("l_lr1e-4", {"T": T, "lr": 1e-4}),
        ("l_lr1e-3", {"T": T, "lr": 1e-3}),
        # O AdamW vs SGD (SGD는 weight decay 0, grad clip 1.0은 모두 같게 유지)
        ("o_sgd_lr0.01", {"T": T, "opt": "sgd", "lr": 0.01, "wd": 0.0}),
        ("o_sgd_lr0.1", {"T": T, "opt": "sgd", "lr": 0.1, "wd": 0.0}),
        ("o_sgd_lr1", {"T": T, "opt": "sgd", "lr": 1.0, "wd": 0.0}),
        ("o_sgdm_lr0.01", {"T": T, "opt": "sgd", "lr": 0.01, "momentum": 0.9, "wd": 0.0}),
        ("o_sgdm_lr0.1", {"T": T, "opt": "sgd", "lr": 0.1, "momentum": 0.9, "wd": 0.0}),
    ]
    # 기준 조건(같은 context)의 step 수 = 5 epoch × (stride=T일 때 epoch당 step)
    base_steps = load(f"e5_T{T}")["steps_per_epoch"] * BASE["epochs"]
    out = []
    for name, c in J:
        if c.pop("_same_steps", False):
            c["steps"] = base_steps
        out.append((name, c))
    return out


def dispatch(job):
    name, c = job
    if c.pop("_resume", False):
        return run_resume_job(name, c)
    return run_job(name, c)


def run_pool(jobs):
    t0 = time.time()
    with Pool(WORKERS) as p:
        for name, val, sec in p.imap_unordered(dispatch, jobs):
            print(f"[{time.time() - t0:6.0f}s] {name:20s} 마지막 val loss {val:.3f} ({sec:.0f}초)", flush=True)
    print(f"전체 {time.time() - t0:.0f}초", flush=True)


def timing():
    """동시에 돌리면 시간이 서로 섞이므로, 설정별 1 step 시간은 혼자 따로 잰다."""
    import torch
    from pretrain_common import Trainer, build_model, build_opt, calc_loss_batch
    torch.set_num_threads(2)
    T = chosen_T()
    cases = {"context 64": {"T": 64}, "context 128": {"T": 128},
             "emb 64": {"T": T, "emb": 64}, "emb 128": {"T": T}, "emb 192": {"T": T, "emb": 192},
             "batch 8": {"T": T}, "batch 16": {"T": T, "B": 16}}
    res = {}
    for k, c in cases.items():
        c = {**BASE, **c}
        model, x = build_model(c), torch.randint(0, 1000, (c["B"], c["T"]))
        opt = build_opt(model, c)
        for i in range(25):
            if i == 5:
                t = time.time()
            opt.zero_grad(); calc_loss_batch(x, x, model, "cpu").backward(); opt.step()
        res[k] = (time.time() - t) / 20 * 1000
        print(f"{k:12s} {res[k]:.1f} ms/step", flush=True)
    json.dump(res, open(os.path.join(RES, "timing.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    what = sys.argv[1]
    get_tokens("light"); get_tokens("smoke")     # 캐시를 먼저 만든다 (worker들이 동시에 encode하지 않도록)
    if what == "phase1":
        run_pool(phase1_jobs())
        print("기준 context =", chosen_T())
    elif what == "phase2":
        T = chosen_T()
        print("기준 context =", T)
        run_pool(phase2_jobs(T))
    elif what == "timing":
        timing()
    elif what == "smoke_test":                   # 코드 확인용: 아주 짧게
        print(run_job("_test", {"steps": 30}))
        print(run_resume_job("_test_resume", {"train_tokens": 3000}))
