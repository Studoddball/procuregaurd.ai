"""Train / select / run the four extra scikit-learn models and save their predictions.

    python -m evaluation.run_extra_models

Naive Bayes, Random Forest, Gradient Boosting and a feed-forward neural network (MLP) on the same
TF-IDF features as approach 2. For each model a small grid is fitted on TRAIN and scored on
VALIDATION macro-F1; the best configuration is saved (models/saved/sk_configs.json), refit on TRAIN,
and used to predict every message. Test / challenge / Indian-set scores are NOT looked at here -
see evaluation/run_evaluation.py. Single fixed random seed (42); no averaging over seeds.
"""
from __future__ import annotations

import itertools
import json
import time

import pandas as pd
from sklearn.metrics import f1_score

from evaluation.common import RESULTS, load_all, write_predictions
from models.sk_models import CONFIG_PATH, LABEL_TEXT, SkModel

GRIDS = {
    "naive_bayes": [dict(variant=v, alpha=a, ngram_max=n, remove_stopwords=sw)
                    for v, a, n, sw in itertools.product(["complement", "multinomial"], [0.1, 0.3, 1.0], [1, 2], [False, True])],
    "random_forest": [dict(n_estimators=e, max_depth=d, ngram_max=n, remove_stopwords=False, max_features=3000)
                      for e, d, n in itertools.product([200, 400], [None, 20], [1, 2])],
    "grad_boost": [dict(n_estimators=e, max_depth=d, learning_rate=0.1, ngram_max=n, remove_stopwords=False, max_features=3000)
                   for e, d, n in itertools.product([100, 200], [2, 3], [1, 2])],
    "mlp": [dict(hidden=h, alpha=a, ngram_max=n, remove_stopwords=False, max_features=None)
            for h, a, n in itertools.product([[64], [128], [128, 64]], [1e-4, 1e-2], [1, 2])],
}


def main():
    df = load_all()
    tr, va = df[df.split == "train"], df[df.split == "val"]
    RESULTS.mkdir(exist_ok=True)
    best_cfgs = {}
    for key, grid in GRIDS.items():
        t0 = time.time()
        rows = []
        for cfg in grid:
            m = SkModel(key, cfg).fit(tr["message"], tr["commitment_status"])
            pred = [p["label"] for p in m.predict(va["message"])]
            rows.append({**{k: str(v) for k, v in cfg.items()}, "val_macro_f1": f1_score(va["commitment_status"], pred, average="macro"),
                         "_cfg": json.dumps(cfg)})
        g = pd.DataFrame(rows)
        # tie-break on validation macro-F1: first listed config wins (grids are ordered simple -> complex)
        g = g.sort_values("val_macro_f1", ascending=False, kind="stable")
        g.drop(columns="_cfg").to_csv(RESULTS / f"grid_{key}.csv", index=False)
        cfg = json.loads(g.iloc[0]["_cfg"])
        cfg["val_macro_f1"] = float(g.iloc[0]["val_macro_f1"])
        cfg["selected_on"] = "validation macro-F1 (train split fitted)"
        best_cfgs[key] = cfg
        model = SkModel(key, {k: v for k, v in cfg.items() if k not in ("val_macro_f1", "selected_on")}).fit(
            tr["message"], tr["commitment_status"])
        write_predictions(key, df, model.predict(df["message"]))
        print(f"{LABEL_TEXT[key]:<32} best val macro-F1 {cfg['val_macro_f1']:.3f}  ({len(grid)} configs, {time.time() - t0:.0f}s)  {cfg}")
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(best_cfgs, indent=2))


if __name__ == "__main__":
    main()
