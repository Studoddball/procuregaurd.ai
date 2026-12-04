"""One interface over the three approaches."""
from __future__ import annotations

from pathlib import Path

from models import rule_based, tfidf_ml, transformer

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

MODEL_KEYS = ["rule_based", "tfidf", "transformer"]


def model_label(key: str) -> str:
    if key == "rule_based":
        return "Rule-Based NLP"
    if key == "tfidf":
        cfg = tfidf_ml.load_config()
        if cfg:
            return "TF-IDF + " + ("Logistic Regression" if cfg["classifier"] == "logreg" else "Linear SVM")
        return "TF-IDF + Logistic Regression / SVM"
    if key == "transformer":
        return "Transformer (DistilBERT)"
    return key


def live_status() -> dict:
    """key -> (available_for_live_analysis, reason_if_not)."""
    s = {"rule_based": (True, "")}
    s["tfidf"] = (True, "") if tfidf_ml.load_config() else (False, "Not configured. Run: python -m evaluation.run_baselines")
    if not transformer.is_trained():
        s["transformer"] = (False, "Not trained yet. Run the Colab notebook or: python -m evaluation.train_transformer")
    else:
        ok, why = transformer.torch_available()
        s["transformer"] = (ok, why)
    return s


def has_predictions(key: str) -> bool:
    return (RESULTS / f"predictions_{key}.csv").exists()


def predict(key: str, texts):
    texts = [str(t) for t in texts]
    if key == "rule_based":
        return rule_based.predict(texts)
    if key == "tfidf":
        return tfidf_ml.predict(texts)
    if key == "transformer":
        return transformer.predict(texts)
    raise KeyError(key)
