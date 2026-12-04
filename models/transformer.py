"""Approach 3 - Pretrained transformer (DistilBERT) fine-tuned for 3-class classification.

Training is done by evaluation/train_transformer.py (CPU: ~10-20 min, free Colab GPU: ~2 min).
It saves the fine-tuned model to models/saved/transformer/. This module only does inference
and imports torch / transformers lazily, so the rest of the app works without them.

NOTE: this file could not be executed in the sandbox where it was written (PyTorch and
Transformers were not installable there). It is standard Hugging Face code, but run
`python -m evaluation.train_transformer --smoke` first and report any error.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "saved" / "transformer"
LABELS = ["Firm", "Conditional", "No Commitment"]
_CACHE: dict = {}


def is_trained() -> bool:
    return (MODEL_DIR / "config.json").exists()


def torch_available() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True, ""
    except Exception as exc:  # ImportError or broken install
        return False, f"torch/transformers not importable ({exc.__class__.__name__}). pip install torch transformers"


def _load():
    if "m" not in _CACHE:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        model.eval()
        _CACHE["m"] = (tok, model, torch)
    return _CACHE["m"]


def predict(texts, batch_size: int = 16, max_length: int = 128):
    texts = [str(t) for t in texts]
    tok, model, torch = _load()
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
