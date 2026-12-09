# 미세 튜닝 실험 공통 코드: 감성 데이터 token 캐시, 파운데이션 모델 불러오기, 데이터로더
# 미세 튜닝은 과제의 prepare_for_classification, last_token_logits, NSMCDataset, calc_loss_batch를 그대로 쓴다.
import sys, os, json, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from torch.utils.data import DataLoader
from src.bpe import BPETokenizer
from src.finetune import (load_sentiment_jsonl, NSMCDataset, prepare_for_classification,
                          calc_loss_batch, calc_accuracy_loader, calc_loss_loader)
from pretrain_common import build_model

RES = os.environ.get("FINETUNE_RES", os.path.join(ROOT, "experiments", "5_finetuning", "results"))
os.makedirs(RES, exist_ok=True)
FOUNDATION = os.environ.get("FOUNDATION", os.path.join(ROOT, "experiments", "4_pretraining", "results", "basic",
                                                       "best_A_drop0.4_epochs30.pt"))
VOCAB_PATH = os.path.join(ROOT, "data", "nsmc_bpe_vocab_basic.json")
PAD = 0


class CachedTokenizer:
    """미리 encode해 둔 결과를 돌려주는 토크나이저 (NSMCDataset에 그대로 넣을 수 있다)."""
    def __init__(self, table):
        self.table = table

    def encode(self, text):
        return list(self.table[text])


def _encode_chunk(texts):
    tok = BPETokenizer().load(VOCAB_PATH)
    return [tok.encode(t) for t in texts]


def get_sentiment_tokens():
    """train/val/test 리뷰 약 20만 개를 한 번만 encode해서 캐시한다 (12개 프로세스로 약 3분)."""
    path = os.path.join(RES, "sentiment_tokens_basic.pt")
    if os.path.exists(path):
        return torch.load(path)
    rows = {n: load_sentiment_jsonl(os.path.join(ROOT, "data", f"nsmc_sentiment_{n}.jsonl"))
            for n in ("train", "val", "test")}
    texts = sorted({r["text"] for rs in rows.values() for r in rs})
    from multiprocessing import Pool
    k = os.cpu_count() or 4
    chunks = [texts[i::k] for i in range(k)]
    t0 = time.time()
    with Pool(k) as p:
        out = p.map(_encode_chunk, chunks)
    table = {}
    for ch, ids in zip(chunks, out):
        table.update(zip(ch, ids))
    print(f"리뷰 {len(texts):,}개 encode {time.time() - t0:.0f}초", flush=True)
    d = {"rows": rows, "table": table}
    torch.save(d, path)
    return d


def load_foundation(drop=None):
    """파운데이션 모델을 체크포인트에 저장된 config 그대로 만들고 가중치를 넣는다."""
    saved = torch.load(FOUNDATION, map_location="cpu")
    c = dict(saved["config"])
    if drop is not None:
        c["drop"] = drop
    model = build_model(c).cpu()
    model.load_state_dict(saved["model_state_dict"])
    return model, c


def trim_collate(batch):
    """배치 안에서 모든 샘플이 pad인 오른쪽 열을 잘라 낸다 (속도용).
    pad는 오른쪽에만 있고 GPT는 causal이라, 잘라도 마지막 유효 token의 출력은 똑같다."""
    x = torch.stack([b[0] for b in batch])
    y = torch.stack([b[1] for b in batch])
    width = max(1, int((x != PAD).sum(dim=1).max()))
    return x[:, :width], y


def make_loaders(d, n_train=None, n_val=None, n_test=None, max_length=128, batch=16, seed=123, trim=True):
    col = trim_collate if trim else None
    tok = CachedTokenizer(d["table"])
    rs = d["rows"]
    tr = NSMCDataset(rs["train"][:n_train], tok, max_length=max_length, pad_token_id=PAD)
    va = NSMCDataset(rs["val"][:n_val], tok, max_length=max_length, pad_token_id=PAD)
    te = NSMCDataset(rs["test"][:n_test], tok, max_length=max_length, pad_token_id=PAD)
    g = torch.Generator().manual_seed(seed)
    return (DataLoader(tr, batch_size=batch, shuffle=True, drop_last=True, generator=g, collate_fn=col),
            DataLoader(va, batch_size=64, shuffle=False, drop_last=False, collate_fn=col),
            DataLoader(te, batch_size=64, shuffle=False, drop_last=False, collate_fn=col))


def n_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
