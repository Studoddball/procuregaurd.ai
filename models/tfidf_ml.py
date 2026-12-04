"""Approach 2 - Traditional ML: TF-IDF + Logistic Regression or linear SVM.

The model is *re-trained from data/supplier_messages.csv (train split)* whenever it is
loaded, using the best configuration stored in models/saved/tfidf_config.json. This takes
about a second, avoids pickle/scikit-learn version problems, and keeps results reproducible.

The configuration is chosen by macro-F1 on the VALIDATION split (evaluation/run_baselines.py);
the test split is never used for model selection.
"""
from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from preprocessing.text import preprocess_for_ml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "models" / "saved" / "tfidf_config.json"
DATA_PATH = ROOT / "data" / "supplier_messages.csv"
LABELS = ["Firm", "Conditional", "No Commitment"]


def make_vectorizer(ngram_max: int = 2, remove_stopwords: bool = False, max_features: int | None = None):
    return TfidfVectorizer(
        lowercase=False, preprocessor=partial(preprocess_for_ml, remove_stopwords=remove_stopwords),
        token_pattern=r"\S+", ngram_range=(1, ngram_max), sublinear_tf=True, min_df=1,
        max_features=max_features,
    )


def make_classifier(kind: str, C: float):
    if kind == "logreg":
        return LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    if kind == "svm":
        return LinearSVC(C=C, class_weight="balanced", max_iter=10000)
    raise ValueError(kind)


class TfidfModel:
    def __init__(self, config: dict):
        self.config = config
        self.vec = make_vectorizer(config["ngram_max"], config["remove_stopwords"])
        self.clf = make_classifier(config["classifier"], config["C"])
        self.fitted = False

    @property
    def display_name(self) -> str:
        kind = "Logistic Regression" if self.config["classifier"] == "logreg" else "Linear SVM"
        return f"TF-IDF + {kind}"

    def fit(self, texts, labels):
        X = self.vec.fit_transform(list(texts))
        self.clf.fit(X, list(labels))
        self.fitted = True
        return self

    def predict(self, texts):
        texts = list(texts)
        X = self.vec.transform(texts)
        pred = self.clf.predict(X)
        has_proba = hasattr(self.clf, "predict_proba")
        proba = self.clf.predict_proba(X) if has_proba else None
        scores = None if has_proba else self.clf.decision_function(X)
        classes = list(self.clf.classes_)
        terms = np.array(self.vec.get_feature_names_out())
        coef = self.clf.coef_
        out = []
        for i, lab in enumerate(pred):
            k = classes.index(lab)
            row = X[i]
            contrib = row.multiply(coef[k]).toarray().ravel() if coef.shape[0] > 1 else row.multiply(coef[0] * (1 if k else -1)).toarray().ravel()
            top = np.argsort(-contrib)[:5]
            top_terms = [(terms[j], float(contrib[j])) for j in top if contrib[j] > 0]
            out.append(dict(
                label=str(lab),
                confidence=float(proba[i][k]) if has_proba else None,
                probabilities={c: float(proba[i][classes.index(c)]) for c in classes} if has_proba else None,
                top_terms=top_terms,
                margin=(float(np.sort(scores[i])[-1] - np.sort(scores[i])[-2]) if scores is not None else None),
            ))
        return out


def load_config(path: Path = CONFIG_PATH) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


_CACHE: dict = {}


def load_model() -> TfidfModel | None:
    """Train on the train split with the saved best config (cached in-process)."""
    cfg = load_config()
    if cfg is None or not DATA_PATH.exists():
        return None
    key = json.dumps(cfg, sort_keys=True)
    if key not in _CACHE:
        df = pd.read_csv(DATA_PATH, keep_default_na=False)
        tr = df[df["split"] == "train"]
        _CACHE[key] = TfidfModel(cfg).fit(tr["message"], tr["commitment_status"])
    return _CACHE[key]


def predict(texts):
    m = load_model()
    if m is None:
        raise RuntimeError("TF-IDF model not configured. Run: python -m evaluation.run_baselines")
    return m.predict(texts)
