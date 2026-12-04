"""Evaluation metrics (pure numpy - verified against scikit-learn in tests/)."""
from __future__ import annotations

import numpy as np

LABELS = ["Firm", "Conditional", "No Commitment"]


def confusion(y_true, y_pred, labels=LABELS):
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            m[idx[t], idx[p]] += 1
    return m


def _safe(a, b):
    return float(a / b) if b else 0.0


def classification_metrics(y_true, y_pred, labels=LABELS) -> dict:
    y_true, y_pred = list(y_true), list(y_pred)
    cm = confusion(y_true, y_pred, labels)
    n = int(cm.sum())
    per = {}
    for i, lab in enumerate(labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        p, r = _safe(tp, tp + fp), _safe(tp, tp + fn)
        per[lab] = dict(precision=p, recall=r, f1=_safe(2 * p * r, p + r), support=int(cm[i, :].sum()))
    # business-critical errors (Firm is the "promise" class)
    firm = labels.index("Firm")
    fp_firm = int(cm[:, firm].sum() - cm[firm, firm])      # something that is NOT firm called Firm
    fn_firm = int(cm[firm, :].sum() - cm[firm, firm])      # a real firm promise that was missed
    cond = labels.index("Conditional")
    return dict(
        n=n,
        accuracy=_safe(np.trace(cm), n),
        macro_precision=float(np.mean([per[l]["precision"] for l in labels])),
        macro_recall=float(np.mean([per[l]["recall"] for l in labels])),
        macro_f1=float(np.mean([per[l]["f1"] for l in labels])),
        per_class=per,
        confusion=cm.tolist(),
        labels=list(labels),
        fp_firm=fp_firm,
        fn_firm=fn_firm,
        conditional_called_firm=int(cm[cond, firm]),
        fp_firm_rate=_safe(fp_firm, int(cm.sum() - cm[firm, :].sum())),   # of all non-firm messages
        fn_firm_rate=_safe(fn_firm, int(cm[firm, :].sum())),              # of all firm messages
    )


def bootstrap_ci(y_true, y_pred, n_boot: int = 2000, seed: int = 42, alpha: float = 0.05):
    """Percentile bootstrap CI for accuracy and macro-F1 (resampling messages).

    This understates uncertainty when messages come from a few templates, because
    messages of one template are not independent. Treat it as a lower bound."""
    rng = np.random.default_rng(seed)
    yt, yp = np.array(list(y_true)), np.array(list(y_pred))
    n = len(yt)
    accs, f1s = [], []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        m = classification_metrics(yt[ix], yp[ix])
        accs.append(m["accuracy"])
        f1s.append(m["macro_f1"])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return dict(accuracy=[float(np.percentile(accs, lo)), float(np.percentile(accs, hi))],
                macro_f1=[float(np.percentile(f1s, lo)), float(np.percentile(f1s, hi))])
