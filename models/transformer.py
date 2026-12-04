"""Approach 3 - Pretrained transformer (DistilBERT) fine-tuned for 3-class classification.

Training is done by evaluation/train_transformer.py (DistilBERT, key "transformer"; or --model xlm-roberta-base --key xlmr) (CPU: ~10-20 min, free Colab GPU: ~2 min).
It saves the fine-tuned model to models/saved/transformer/. This module only does inference
and imports torch / transformers lazily, so the rest of the app works without them.

The DistilBERT path was verified end-to-end on a Colab T4 (training + prediction). The XLM-RoBERTa
path uses the same code with a different checkpoint and has not been run yet.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRS = {"transformer": ROOT / "models" / "saved" / "transformer",     # DistilBERT
              "xlmr": ROOT / "models" / "saved" / "xlmr"}                   # XLM-RoBERTa (multilingual)
MODEL_DIR = MODEL_DIRS["transformer"]
LABELS = ["Firm", "Conditional", "No Commitment"]
_CACHE: dict = {}


def is_trained(key: str = "transformer") -> bool:
    return (MODEL_DIRS[key] / "config.json").exists()


def torch_available() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True, ""
    except Exception as exc:  # ImportError or broken install
        return False, f"torch/transformers not importable ({exc.__class__.__name__}). pip install torch transformers"


def _load(key: str = "transformer"):
    if key not in _CACHE:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_DIRS[key])
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIRS[key])
        model.eval()
        _CACHE[key] = (tok, model, torch)
    return _CACHE[key]


def predict(texts, batch_size: int = 16, max_length: int = 128, key: str = "transformer"):
    texts = [str(t) for t in texts]
    tok, model, torch = _load(key)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], truncation=True, max_length=max_length,
                      padding=True, return_tensors="pt")
            probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
            for p in probs:
                k = int(p.argmax())
                out.append(dict(label=id2label[k], confidence=float(p[k]),
                                probabilities={id2label[j]: float(p[j]) for j in range(len(p))}))
    return out
