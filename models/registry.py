"""One interface over all approaches."""
from __future__ import annotations

from pathlib import Path

from models import neural_torch, rule_based, sk_models, tfidf_ml, transformer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# display / evaluation order
MODEL_KEYS = ["rule_based", "tfidf", "naive_bayes", "random_forest", "grad_boost", "mlp",
              "lstm", "cnn", "transformer", "xlmr"]
SK_KEYS = sk_models.KEYS
TORCH_KEYS = list(neural_torch.ARCHS)          # lstm, cnn
TRANSFORMER_KEYS = ["transformer", "xlmr"]

_TORCH_LABELS = {"lstm": "Neural Network - BiLSTM (PyTorch)", "cnn": "Neural Network - TextCNN (PyTorch)"}
_TRANSFORMER_LABELS = {"transformer": "Transformer (DistilBERT)", "xlmr": "Transformer (XLM-RoBERTa, multilingual)"}
_TRAIN_HINT = {
    "lstm": "python -m evaluation.train_neural --arch lstm",
    "cnn": "python -m evaluation.train_neural --arch cnn",
    "transformer": "python -m evaluation.train_transformer",
    "xlmr": "python -m evaluation.train_transformer --model xlm-roberta-base --key xlmr --lr 2e-5 --epochs 6 --warmup 0.1",
}


def model_label(key: str) -> str:
    if key == "rule_based":
        return "Rule-Based NLP"
    if key == "tfidf":
        cfg = tfidf_ml.load_config()
        if cfg:
            return "TF-IDF + " + ("Logistic Regression" if cfg["classifier"] == "logreg" else "Linear SVM")
        return "TF-IDF + Logistic Regression / SVM"
    if key in SK_KEYS:
        return sk_models.label_for(key)
    if key in _TORCH_LABELS:
        return _TORCH_LABELS[key]
    if key in _TRANSFORMER_LABELS:
        return _TRANSFORMER_LABELS[key]
    return key


def live_status() -> dict:
    """key -> (available_for_live_analysis, reason_if_not)."""
    s = {"rule_based": (True, "")}
    s["tfidf"] = (True, "") if tfidf_ml.load_config() else (False, "Not configured. Run: python -m evaluation.run_baselines")
    cfgs = sk_models.load_configs()
    for k in SK_KEYS:
        s[k] = (True, "") if k in cfgs else (False, "Not configured. Run: python -m evaluation.run_extra_models")
    for k in TORCH_KEYS:
        if not neural_torch.is_trained(k):
            s[k] = (False, f"Not trained yet. Run the Colab notebook or: {_TRAIN_HINT[k]}")
        else:
            s[k] = neural_torch.torch_available()
    for k in TRANSFORMER_KEYS:
        if not transformer.is_trained(k):
            s[k] = (False, f"Not trained yet. Run the Colab notebook or: {_TRAIN_HINT[k]}")
        else:
            s[k] = transformer.torch_available()
    return s


def has_predictions(key: str) -> bool:
    return (RESULTS / f"predictions_{key}.csv").exists()


def predict(key: str, texts):
    texts = [str(t) for t in texts]
    if key == "rule_based":
        return rule_based.predict(texts)
    if key == "tfidf":
        return tfidf_ml.predict(texts)
    if key in SK_KEYS:
        return sk_models.predict(key, texts)
    if key in TORCH_KEYS:
        return neural_torch.predict(key, texts)
    if key in TRANSFORMER_KEYS:
        return transformer.predict(texts, key=key)
    raise KeyError(key)
