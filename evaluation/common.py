"""Shared data loading for the evaluation scripts."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
LABELS = ["Firm", "Conditional", "No Commitment"]


def load_main() -> pd.DataFrame:
    return pd.read_csv(DATA / "supplier_messages.csv", keep_default_na=False)


def load_challenge() -> pd.DataFrame:
    return pd.read_csv(DATA / "challenge_set.csv", keep_default_na=False)


def load_indian() -> pd.DataFrame:
    """Independently written Indian-English test set (never used for training or tuning)."""
    return pd.read_csv(DATA / "indian_test_set.csv", keep_default_na=False)


def load_all() -> pd.DataFrame:
    """Main dataset + challenge set + Indian test set (split: train / val / test / challenge / indian)."""
    return pd.concat([load_main(), load_challenge(), load_indian()], ignore_index=True)


def write_predictions(key: str, df: pd.DataFrame, preds: list[dict]) -> Path:
    out = pd.DataFrame({
        "message_id": df["message_id"].values,
        "split": df["split"].values,
        "true_label": df["commitment_status"].values,
        "pred_label": [p["label"] for p in preds],
        "confidence": [p.get("confidence") for p in preds],
        "details": [";".join(p.get("rules", [])) if p.get("rules") else "" for p in preds],
    })
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"predictions_{key}.csv"
    out.to_csv(path, index=False)
    return path
