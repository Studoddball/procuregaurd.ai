"""Glue: classify messages with a chosen model and run information extraction."""
from __future__ import annotations

import pandas as pd

from extraction.extractor import apply_class, extract
from models import registry
from utils.config import DISPLAY, RECOMMENDATION, RISK_INDICATOR


def analyse(key: str, texts):
    """-> list of (prediction dict, class-adjusted Extraction)."""
    texts = [str(t) for t in texts]
    preds = registry.predict(key, texts)
    return [(p, apply_class(extract(t), p["label"])) for t, p in zip(texts, preds)]


def results_table(ids, texts, results, model_name: str) -> pd.DataFrame:
    rows = []
    for i, t, (p, ex) in zip(ids, texts, results):
        rows.append({
            "id": i, "model": model_name, "predicted_class": DISPLAY[p["label"]],
            "confidence": None if p.get("confidence") is None else round(float(p["confidence"]), 4),
            "delivery_timeline": ex.timeline, "delivery_date": ex.delivery_date,
            "quantity": ex.quantity, "product": ex.product, "action": ex.action,
            "conditions": ex.condition_text, "supplier_from_signature": ex.supplier,
            "risk_indicator": RISK_INDICATOR[p["label"]], "suggested_action": RECOMMENDATION[p["label"]],
            "evidence": ex.evidence, "message": t,
        })
    return pd.DataFrame(rows)
