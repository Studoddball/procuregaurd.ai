"""Extra scikit-learn approaches on the SAME TF-IDF features as approach 2:

    naive_bayes    TF-IDF + (Complement / Multinomial) Naive Bayes
    random_forest  TF-IDF + Random Forest
    grad_boost     TF-IDF + Gradient Boosting (decision trees)
    mlp            TF-IDF + feed-forward neural network (multi-layer perceptron)

Like the TF-IDF + linear model, each one is re-trained from the train split whenever it is loaded,
using the configuration chosen on the VALIDATION split by evaluation/run_extra_models.py
(stored in models/saved/sk_configs.json). Nothing here uses the test, challenge or Indian sets.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neural_network import MLPClassifier

from models.tfidf_ml import make_vectorizer

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "models" / "saved" / "sk_configs.json"
DATA_PATH = ROOT / "data" / "supplier_messages.csv"
SEED = 42

LABEL_TEXT = {
    "naive_bayes": "TF-IDF + Naive Bayes",
    "random_forest": "TF-IDF + Random Forest",
    "grad_boost": "TF-IDF + Gradient Boosting",
    "mlp": "TF-IDF + Neural Network (MLP)",
}
KEYS = list(LABEL_TEXT)


def make_classifier(key: str, cfg: dict):
    if key == "naive_bayes":
        cls = ComplementNB if cfg["variant"] == "complement" else MultinomialNB
        return cls(alpha=cfg["alpha"])
    if key == "random_forest":
        return RandomForestClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                                      class_weight="balanced", random_state=SEED, n_jobs=1)
    if key == "grad_boost":
        return GradientBoostingClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                                          learning_rate=cfg["learning_rate"], random_state=SEED)
    if key == "mlp":
        return MLPClassifier(hidden_layer_sizes=tuple(cfg["hidden"]), alpha=cfg["alpha"], max_iter=400,
                             random_state=SEED)
    raise KeyError(key)


class SkModel:
    def __init__(self, key: str, cfg: dict):
        self.key, self.cfg = key, cfg
        self.vec = make_vectorizer(cfg["ngram_max"], cfg["remove_stopwords"], cfg.get("max_features"))
        self.clf = make_classifier(key, cfg)

    def fit(self, texts, labels):
        X = self.vec.fit_transform(list(texts))
        self.clf.fit(X, list(labels))
        return self

    def predict(self, texts):
        X = self.vec.transform(list(texts))
        proba = self.clf.predict_proba(X)
        classes = list(self.clf.classes_)
        terms = np.array(self.vec.get_feature_names_out())
        out = []
        for i in range(X.shape[0]):
            k = int(proba[i].argmax())
            top_terms = []
            if self.key == "naive_bayes":   # class-specific evidence; other models have no per-class term weights
                lp = self.clf.feature_log_prob_
                diff = lp[k] - np.delete(lp, k, axis=0).mean(axis=0)
                contrib = X[i].multiply(diff).toarray().ravel()
                top = np.argsort(-contrib)[:5]
                top_terms = [(terms[j], float(contrib[j])) for j in top if contrib[j] > 0]
            out.append(dict(label=str(classes[k]), confidence=float(proba[i][k]),
                            probabilities={c: float(proba[i][classes.index(c)]) for c in classes},
                            top_terms=top_terms))
        return out


def load_configs(path: Path = CONFIG_PATH) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


_CACHE: dict = {}


def load_model(key: str) -> SkModel | None:
    cfg = load_configs().get(key)
    if cfg is None or not DATA_PATH.exists():
        return None
    ck = (key, json.dumps(cfg, sort_keys=True))
    if ck not in _CACHE:
        df = pd.read_csv(DATA_PATH, keep_default_na=False)
        tr = df[df["split"] == "train"]
        _CACHE[ck] = SkModel(key, cfg).fit(tr["message"], tr["commitment_status"])
    return _CACHE[ck]


def predict(key: str, texts):
    m = load_model(key)
    if m is None:
        raise RuntimeError(f"{LABEL_TEXT[key]} not configured. Run: python -m evaluation.run_extra_models")
    return m.predict(texts)


def label_for(key: str) -> str:
    cfg = load_configs().get(key)
    if key == "naive_bayes" and cfg:
        return "TF-IDF + " + ("Complement" if cfg["variant"] == "complement" else "Multinomial") + " Naive Bayes"
    return LABEL_TEXT[key]
