"""Approaches 6 and 7 - neural networks trained FROM SCRATCH in PyTorch: BiLSTM and TextCNN.

    lstm  embedding -> bidirectional LSTM -> max-pool over time -> linear
    cnn   embedding -> parallel 1-D convolutions (kernel 2, 3, 4) -> max-pool over time -> linear

Honest notes
  * Word embeddings are randomly initialised and learned from the ~1,100 training messages only
    (no pretrained GloVe / word2vec: this project has no network access when built). Expect these
    models to need more data than DistilBERT to do well.
  * The input is the same normalised text the TF-IDF models use (numbers -> <num>, codes -> <ref>).
  * Training: evaluation/train_neural.py (free Colab GPU; CPU also works, it is small).
  * torch is imported lazily so the rest of the app runs without it.
  * This code could NOT be executed where it was written (PyTorch is not installable there). Run
    `python -m evaluation.train_neural --arch lstm --smoke` first and report any error.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from preprocessing.text import preprocess_for_ml

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["Firm", "Conditional", "No Commitment"]
PAD, UNK = "<pad>", "<unk>"
MAX_LEN = 96
ARCHS = ("lstm", "cnn")
_CACHE: dict = {}


def model_dir(arch: str) -> Path:
    return ROOT / "models" / "saved" / arch


def is_trained(arch: str) -> bool:
    return (model_dir(arch) / "model.pt").exists() and (model_dir(arch) / "vocab.json").exists()


def torch_available() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        return True, ""
    except Exception as exc:
        return False, f"torch not importable ({exc.__class__.__name__}). pip install torch"


def tokenize(text: str) -> list[str]:
    return preprocess_for_ml(str(text), remove_stopwords=False).split()


def build_vocab(texts, min_freq: int = 1) -> dict:
    """Vocabulary from the TRAIN texts only."""
    cnt = Counter(t for x in texts for t in tokenize(x))
    itos = [PAD, UNK] + sorted(w for w, c in cnt.items() if c >= min_freq)
    return {w: i for i, w in enumerate(itos)}


def encode(texts, vocab: dict, max_len: int = MAX_LEN):
    """-> (list of id lists, lengths). Every sequence has at least 4 ids so the widest convolution fits."""
    unk, pad = vocab[UNK], vocab[PAD]
    ids, lens = [], []
    for x in texts:
        seq = [vocab.get(t, unk) for t in tokenize(x)][:max_len] or [unk]
        lens.append(len(seq))
        seq = seq + [pad] * max(0, 4 - len(seq))
        ids.append(seq)
    return ids, lens


def build_net(arch: str, vocab_size: int, emb: int = 100, hidden: int = 64, dropout: float = 0.3, n_filters: int = 100):
    import torch
    from torch import nn

    class BiLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
            self.drop = nn.Dropout(dropout)
            self.rnn = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
            self.out = nn.Linear(2 * hidden, len(LABELS))

        def forward(self, x, lengths):
            e = self.drop(self.emb(x))
            packed = nn.utils.rnn.pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = self.rnn(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
            mask = (torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]).unsqueeze(-1)
            pooled = h.masked_fill(~mask, float("-inf")).max(dim=1).values
            return self.out(self.drop(pooled))

    class TextCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
            self.drop = nn.Dropout(dropout)
            self.convs = nn.ModuleList([nn.Conv1d(emb, n_filters, k) for k in (2, 3, 4)])
            self.out = nn.Linear(3 * n_filters, len(LABELS))

        def forward(self, x, lengths):
            e = self.drop(self.emb(x)).transpose(1, 2)           # (batch, emb, seq)
            feats = [torch.relu(c(e)).max(dim=2).values for c in self.convs]
            return self.out(self.drop(torch.cat(feats, dim=1)))

    return {"lstm": BiLSTM, "cnn": TextCNN}[arch]()


def to_batch(ids, lens, torch, device):
    width = max(len(s) for s in ids)
    x = torch.tensor([s + [0] * (width - len(s)) for s in ids], dtype=torch.long, device=device)
    return x, torch.tensor(lens, dtype=torch.long, device=device)


def _load(arch: str):
    if arch not in _CACHE:
        import torch
        meta = json.loads((model_dir(arch) / "meta.json").read_text())
        vocab = json.loads((model_dir(arch) / "vocab.json").read_text())
        net = build_net(arch, len(vocab), **meta["hparams"])
        net.load_state_dict(torch.load(model_dir(arch) / "model.pt", map_location="cpu"))
        net.eval()
        _CACHE[arch] = (net, vocab, torch)
    return _CACHE[arch]


def predict(arch: str, texts, batch_size: int = 64):
    texts = [str(t) for t in texts]
    net, vocab, torch = _load(arch)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            ids, lens = encode(texts[i:i + batch_size], vocab)
            x, l = to_batch(ids, lens, torch, "cpu")
            probs = torch.softmax(net(x, l), dim=-1).numpy()
            for p in probs:
                k = int(p.argmax())
                out.append(dict(label=LABELS[k], confidence=float(p[k]),
                                probabilities={LABELS[j]: float(p[j]) for j in range(len(LABELS))}))
    return out
