"""Train / run the two non-neural approaches and save their predictions.

    python -m evaluation.run_baselines

* Rule-based: rules were written looking at train + val only.
* TF-IDF: a small grid (classifier x n-gram x stop-word removal x C) is fitted on TRAIN and
  scored on VALIDATION macro-F1. The best configuration is saved and used everywhere.
* Test and challenge scores are NOT printed here - see evaluation/run_evaluation.py.
"""
from __future__ import annotations

import itertools
import json

import pandas as pd
from sklearn.metrics import f1_score

from evaluation.common import RESULTS, load_all, write_predictions
from models import rule_based
from models.tfidf_ml import CONFIG_PATH, TfidfModel


def main():
    df = load_all()
    RESULTS.mkdir(exist_ok=True)

    # 1) rule-based
    rb = rule_based.predict(df["message"])
    write_predictions("rule_based", df, rb)
    print("rule-based predictions written")

    # 2) TF-IDF grid on validation
    tr, va = df[df.split == "train"], df[df.split == "val"]
    rows = []
    for clf, ngram, sw, C in itertools.product(["logreg", "svm"], [1, 2, 3], [False, True], [0.1, 1, 10, 100]):
        cfg = dict(classifier=clf, ngram_max=ngram, remove_stopwords=sw, C=C)
        m = TfidfModel(cfg).fit(tr["message"], tr["commitment_status"])
        pred = [p["label"] for p in m.predict(va["message"])]
        rows.append({**cfg, "val_macro_f1": f1_score(va["commitment_status"], pred, average="macro"),
                     "val_accuracy": float((pd.Series(pred).values == va["commitment_status"].values).mean())})
    grid = pd.DataFrame(rows)
    # tie-break: higher val F1, then logistic regression (gives probabilities), then simpler model
    grid["_lr"] = (grid.classifier == "logreg").astype(int)
    grid = grid.sort_values(["val_macro_f1", "_lr", "ngram_max", "C"], ascending=[False, False, True, True]).drop(columns="_lr")
    grid.to_csv(RESULTS / "tfidf_grid.csv", index=False)
    best = grid.iloc[0]
    cfg = dict(classifier=str(best.classifier), ngram_max=int(best.ngram_max),
               remove_stopwords=bool(best.remove_stopwords), C=float(best.C),
               val_macro_f1=float(best.val_macro_f1),
               selected_on="validation macro-F1 (train split fitted)")
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))
    print("best TF-IDF config:", cfg)

    model = TfidfModel(cfg).fit(tr["message"], tr["commitment_status"])
    write_predictions("tfidf", df, model.predict(df["message"]))
    print("tfidf predictions written")


if __name__ == "__main__":
    main()
