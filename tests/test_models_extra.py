"""Tests for the extra scikit-learn models and the torch-free parts of the PyTorch models."""
import numpy as np
import pytest

from models import neural_torch as nt
from models import registry, sk_models


@pytest.mark.parametrize("key", sk_models.KEYS)
def test_sk_model_predicts_with_probabilities(key):
    out = registry.predict(key, ["We confirm delivery within 3 days.", "We will revert shortly.",
                                 "We expect to deliver in 10 days, subject to stock availability."])
    assert len(out) == 3
    for o in out:
        assert o["label"] in ("Firm", "Conditional", "No Commitment")
        assert abs(sum(o["probabilities"].values()) - 1) < 1e-6
        assert o["confidence"] == pytest.approx(max(o["probabilities"].values()))


def test_every_model_key_has_a_label_and_status():
    st = registry.live_status()
    for k in registry.MODEL_KEYS:
        assert registry.model_label(k) and k in st


def test_neural_tokenizer_vocab_encode():
    vocab = nt.build_vocab(["We will deliver in 5 days.", "We cannot confirm."])
    assert vocab[nt.PAD] == 0 and vocab[nt.UNK] == 1
    ids, lens = nt.encode(["We will deliver in 9 days.", "", "zzz unseen"], vocab)
    assert all(len(s) >= 4 for s in ids)          # widest convolution (4) always fits
    assert lens[0] == len(nt.tokenize("We will deliver in 9 days."))
    assert lens[1] == 1 and vocab[nt.UNK] in ids[1]  # empty text -> a single <unk>
    # numbers are masked, so "5 days" and "9 days" produce identical ids
    a, _ = nt.encode(["deliver in 5 days"], vocab)
    b, _ = nt.encode(["deliver in 9 days"], vocab)
    assert a == b


def test_vocab_is_built_from_given_texts_only():
    v = nt.build_vocab(["alpha beta"])
    assert "alpha" in v and "gamma" not in v


def test_predictions_files_exist_for_trained_sk_models():
    import pandas as pd
    for k in sk_models.KEYS:
        p = pd.read_csv(registry.RESULTS / f"predictions_{k}.csv", keep_default_na=False)
        assert set(p["split"]) >= {"train", "val", "test", "challenge", "indian"}
        assert np.isfinite(p["confidence"].astype(float)).all()
