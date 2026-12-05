# -*- coding: utf-8 -*-
"""
FastBPETokenizer(optimized/bpe_fast.py)가 과제 버전 BPETokenizer(src/bpe.py)와
같은 결과를 내는지 확인한다. 최적화는 속도만 바꾸고 결과는 바꾸지 않아야 한다.

    python -m pytest optimized/test_bpe_fast.py -v
"""
from pathlib import Path

import sys

import pytest

# optimized/로 옮겨서 tests/conftest.py가 자동으로 안 불린다 → 경로를 직접 넣는다
_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "tests"), str(_ROOT / "src"), str(_ROOT / "optimized")]

from conftest import *  # noqa

from bpe import BPETokenizer
from bpe_fast import FastBPETokenizer

ROOT = Path(__file__).resolve().parent.parent
LM_TRAIN = ROOT / "data" / "nsmc_lm_train.txt"
LM_VAL = ROOT / "data" / "nsmc_lm_val.txt"
SMOKE_VOCAB = ROOT / "data" / "nsmc_bpe_vocab_smoke.json"
LIGHT_VOCAB = ROOT / "data" / "nsmc_bpe_vocab_light.json"

needs_data = pytest.mark.skipif(not LM_TRAIN.exists(), reason="python download_data.py 먼저 실행")

SAMPLES = [
    "",
    "a",
    "aaaaaa",
    "abababcabab",
    "이 영화 정말 재미있다!!!",
    "배우 연기가 좋았고 결말이 아쉬웠다 ㅋㅋ 😀",
    "1편에 비해서는 떨어지는 개연성과 완성도.",
]


def same_vocab(a: BPETokenizer, b: BPETokenizer) -> bool:
    return a.merges == b.merges and a.id_to_token == b.id_to_token


class TestTrainSameResult:
    def test_toy_corpus(self):
        text = "aaabdaaabac" * 3 + "abcd abcd ab"
        ref = BPETokenizer(vocab_size=280).train(text)
        fast = FastBPETokenizer(vocab_size=280).train(text)
        assert same_vocab(ref, fast)

    def test_empty_corpus(self):
        ref = BPETokenizer(vocab_size=300).train("")
        fast = FastBPETokenizer(vocab_size=300).train("")
        assert same_vocab(ref, fast)
        assert fast.merges == []

    @needs_data
    @pytest.mark.parametrize("chars,vocab", [(5_000, 300), (5_000, 1000), (20_000, 600)])
    def test_nsmc_corpus(self, chars, vocab):
        text = LM_TRAIN.read_text(encoding="utf-8")[:chars]
        ref = BPETokenizer(vocab_size=vocab).train(text)
        fast = FastBPETokenizer(vocab_size=vocab).train(text)
        assert same_vocab(ref, fast)

    @needs_data
    def test_matches_supplied_smoke_vocab(self):
        text = LM_TRAIN.read_text(encoding="utf-8")[:5_000]
        fast = FastBPETokenizer(vocab_size=300).train(text)
        supplied = BPETokenizer().load(SMOKE_VOCAB)
        assert same_vocab(fast, supplied)


    @needs_data
    def test_matches_supplied_light_vocab(self):
        """Light 규모(10만 자, vocab 1,000). 과제 버전으로 학습하면 수십 초 걸리므로 제공 vocab과 비교한다."""
        text = LM_TRAIN.read_text(encoding="utf-8")[:100_000]
        fast = FastBPETokenizer(vocab_size=1000).train(text)
        supplied = BPETokenizer().load(LIGHT_VOCAB)
        assert same_vocab(fast, supplied)


class TestEncodeSameResult:
    @pytest.mark.parametrize("text", SAMPLES)
    @pytest.mark.parametrize("add_bos_eos", [False, True])
    def test_samples(self, text, add_bos_eos):
        corpus = "".join(SAMPLES) * 5
        ref = BPETokenizer(vocab_size=320).train(corpus)
        fast = FastBPETokenizer(vocab_size=320)
        fast.id_to_token, fast.token_to_id, fast.merges = ref.id_to_token, ref.token_to_id, ref.merges
        assert fast.encode(text, add_bos_eos) == ref.encode(text, add_bos_eos)

    @needs_data
    def test_light_vocab_on_val_reviews(self):
        reviews = [r for r in LM_VAL.read_text(encoding="utf-8").splitlines() if r.strip()][:300]
        ref = BPETokenizer().load(LIGHT_VOCAB)
        fast = FastBPETokenizer().load(LIGHT_VOCAB)
        for review in reviews:
            ids = fast.encode(review)
            assert ids == ref.encode(review)
            assert fast.decode(ids) == review


@needs_data
def test_saved_file_is_interchangeable(tmp_path):
    text = LM_TRAIN.read_text(encoding="utf-8")[:5_000]
    path = tmp_path / "vocab.json"
    FastBPETokenizer(vocab_size=400).train(text).save(path)
    loaded = BPETokenizer().load(path)
    assert same_vocab(loaded, BPETokenizer(vocab_size=400).train(text))
