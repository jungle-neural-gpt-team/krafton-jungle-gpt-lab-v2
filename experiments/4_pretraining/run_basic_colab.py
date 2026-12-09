# 사전 학습 실험을 Basic 규모로 다시 돌린다 (Colab GPU용, 조건을 하나씩 차례로 실행).
#   Basic = 사전 학습 텍스트 전체(약 138만 자), vocab 3000, context 128, emb 192, 헤드 6, 블록 4, batch 16, 2 epoch
#   python experiments/4_pretraining/run_basic_colab.py prep    # Basic 어휘 학습 + token 캐시
#   python experiments/4_pretraining/run_basic_colab.py run     # 실험 실행 (이미 끝난 조건은 건너뜀)
#   python experiments/4_pretraining/run_basic_colab.py test    # 코드 확인용 아주 짧은 실행
import sys, os, time, shutil
sys.path.insert(0, os.path.dirname(__file__))
import torch
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))  # 공통 코드 폴더
os.environ.setdefault("PRETRAIN_RES", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "basic"))  # Basic 결과 폴더
from pretrain_common import ROOT, RES, BASIC_BASE, DEVICE, run_job, run_resume_job, get_tokens

VOCAB_PATH = os.path.join(ROOT, "data", "nsmc_bpe_vocab_basic.json")


def prep():
    """Basic 어휘를 과제의 src/bpe.py(BPETokenizer)로 학습하고, 학습 텍스트 전체를 encode해 캐시한다.
    (PDF 5.2절 기준 어휘 학습 약 9분, encode 약 2~5분. Colab CPU에서는 더 걸릴 수 있음)"""
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from bpe import BPETokenizer
    text = open(os.path.join(ROOT, "data", "nsmc_lm_train.txt"), encoding="utf-8").read()
    saved = os.path.join(RES, "nsmc_bpe_vocab_basic.json")     # 드라이브에도 저장해 런타임이 끊겨도 다시 학습하지 않음
    if not os.path.exists(VOCAB_PATH) and os.path.exists(saved):
        shutil.copy(saved, VOCAB_PATH)
    if not os.path.exists(VOCAB_PATH):
        t = time.time()
        BPETokenizer(vocab_size=3000).train(text).save(VOCAB_PATH)
        print(f"Basic 어휘 학습 {time.time() - t:.0f}초", flush=True)
    if not os.path.exists(saved):
        shutil.copy(VOCAB_PATH, saved)
    path = os.path.join(RES, "tokens_basic.pt")
    if not os.path.exists(path):
        tok = BPETokenizer().load(VOCAB_PATH)
        va = open(os.path.join(ROOT, "data", "nsmc_lm_val.txt"), encoding="utf-8").read()
        t = time.time()
        torch.save({"train": tok.encode(text), "val": tok.encode(va),
                    "train_chars": len(text), "val_chars": len(va)}, path)
        print(f"encode {time.time() - t:.0f}초", flush=True)
    d = get_tokens("basic")
    print(f"train token {len(d['train']):,} / val token {len(d['val']):,}", flush=True)


def B(**kw):
    return {**BASIC_BASE, **kw}


JOBS = [
    # 기준 (D 히트맵용으로 학습 전·후 가중치 저장)
    ("basic_base", B(save_states=True)),
    ("basic_seed_456", B(seed=456)),
    ("basic_seed_789", B(seed=789)),
    # E2 epoch: 10 epoch 한 번 (Basic 기준은 2 epoch)
    ("basic_e2_epochs10", B(epochs=10)),
    # E5 context: 64 (기준 128)
    ("basic_e5_T64", B(T=64)),
    # E6 stride: 같은 step 수 (기준 2 epoch의 step 수)
    ("basic_e6_stride_half", B(stride=64, _same_steps=True)),
    ("basic_e6_stride_quarter", B(stride=32, _same_steps=True)),
    # E7 emb_dim: 헤드 6으로 나눠떨어지는 96 / 288 (기준 192)
    ("basic_e7_emb96", B(emb=96)),
    ("basic_e7_emb288", B(emb=288)),
    # E8 batch: 8 / 32 (기준 16), 2 epoch = 같은 학습 token 수
    ("basic_e8_batch8", B(B=8)),
    ("basic_e8_batch32", B(B=32)),
    # B2 드롭아웃: 학습 텍스트를 일부러 적게(약 4만 자 = 24,000 token), 40 epoch
    ("basic_b2_small_drop0", B(drop=0.0, train_tokens=24000, epochs=40)),
    ("basic_b2_small_drop01", B(drop=0.1, train_tokens=24000, epochs=40)),
    # 드롭아웃 그리드 (기준 0.1)
    ("basic_grid_drop0", B(drop=0.0)),
    ("basic_grid_drop02", B(drop=0.2)),
    ("basic_grid_drop03", B(drop=0.3)),
    # C 코잘 마스크 끄기
    ("basic_c_nomask", B(causal=False)),
    # H 헤드 수 1 / 2 / 3 (기준 6)
    ("basic_h_heads1", B(heads=1)),
    ("basic_h_heads2", B(heads=2)),
    ("basic_h_heads3", B(heads=3)),
    # W 가중치 묶기 (임베딩 초기값 / 출력 층 초기값)
    ("basic_w_tied", B(tie=True)),
    ("basic_w_tied_init", B(tie=True, tie_init="linear")),
    # L 학습률 (기준 3e-4)
    ("basic_l_lr1e-4", B(lr=1e-4)),
    ("basic_l_lr1e-3", B(lr=1e-3)),
    # O AdamW vs SGD (SGD는 weight decay 0, grad clip 1.0은 모두 같게 유지)
    ("basic_o_sgd_lr0.01", B(opt="sgd", lr=0.01, wd=0.0)),
    ("basic_o_sgd_lr0.1", B(opt="sgd", lr=0.1, wd=0.0)),
    ("basic_o_sgd_lr1", B(opt="sgd", lr=1.0, wd=0.0)),
    ("basic_o_sgdm_lr0.01", B(opt="sgd", lr=0.01, momentum=0.9, wd=0.0)),
    ("basic_o_sgdm_lr0.1", B(opt="sgd", lr=0.1, momentum=0.9, wd=0.0)),
    # S 옵티마이저 상태 저장: 2 epoch 후 이어서 2 epoch
    ("basic_s_resume", B(_resume=True)),
    # E1 규모: Smoke·Light 결과는 로컬(results/light)에 있고, 여기서는 Basic 기준(basic_base)을 쓴다
]


def run(jobs, max_steps=None):
    import json
    from pretrain_common import load
    print("device =", DEVICE, flush=True)
    t0 = time.time()
    for name, c in jobs:
        if os.path.exists(os.path.join(RES, f"{name}.json")):
            print(f"{name}: 이미 있음, 건너뜀", flush=True)
            continue
        c = dict(c)
        resume = c.pop("_resume", False)
        if c.pop("_same_steps", False):
            c["steps"] = load("basic_base")["steps_per_epoch"] * c["epochs"]
        if max_steps:
            c["steps"] = max_steps
        _, val, sec = (run_resume_job if resume else run_job)(name, c)
        print(f"[{time.time() - t0:6.0f}s] {name:26s} 마지막 val loss {val:.3f} ({sec:.0f}초)", flush=True)
    print(f"전체 {time.time() - t0:.0f}초", flush=True)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "prep":
        prep()
    elif what == "run":
        run(JOBS)
    elif what == "test":
        run([("_t_base", B(train_tokens=20000)), ("_t_resume", B(_resume=True, train_tokens=5000, epochs=1))], max_steps=5)
