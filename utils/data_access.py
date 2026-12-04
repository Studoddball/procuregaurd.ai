"""Data loading helpers (pure pandas - no Streamlit imports, so they are unit-testable)."""
from __future__ import annotations

import io
import json
import re
from functools import lru_cache

import pandas as pd

from extraction.extractor import NS, apply_class, extract
from utils.config import DATA, MAX_MESSAGE_CHARS, MAX_UPLOAD_ROWS, RESULTS, SCOPES


def _mtime(path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA / "supplier_messages.csv", keep_default_na=False)


def load_metrics():
    p = RESULTS / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def available_prediction_keys():
    from models.registry import MODEL_KEYS
    return [k for k in MODEL_KEYS if (RESULTS / f"predictions_{k}.csv").exists()]


def timeline_to_days(text: str):
    """'7 days' -> 7, '2 weeks' -> 14, '10-12 days' -> 11 (midpoint), '5 working days' -> 7 (x7/5)."""
    m = re.match(r"^(\d+)(?:-(\d+))?\s+(hours?|days?|working days?|weeks?|months?)$", str(text))
    if not m:
        return None
    a = float(m.group(1))
    b = float(m.group(2)) if m.group(2) else a
    v = (a + b) / 2
    unit = m.group(3)
    f = {"hour": 1 / 24, "day": 1, "working day": 7 / 5, "week": 7, "month": 30}[unit.rstrip("s")]
    return v * f


@lru_cache(maxsize=16)
def _frame_cached(key: str, scope: str, pred_mtime: float, data_mtime: float) -> pd.DataFrame:
    ds = load_dataset()
    pr = pd.read_csv(RESULTS / f"predictions_{key}.csv", keep_default_na=False)
    pr = pr[["message_id", "pred_label", "confidence"]]
    df = ds.merge(pr, on="message_id", how="inner")
    if scope == SCOPES[1]:
        df = df[df["split"] == "test"]
    rows = []
    for r in df.itertuples():
        ex = apply_class(extract(r.message), r.pred_label)
        rows.append(dict(
            x_timeline=ex.timeline, x_date=ex.delivery_date, x_quantity=ex.quantity,
            x_product=ex.product, x_conditions=ex.condition_text,
            x_condition_main=(ex.conditions[0]["category"] if ex.conditions else NS),
        ))
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["timeline_days"] = out["x_timeline"].map(timeline_to_days)
    out["received_date"] = pd.to_datetime(out["received_date"], errors="coerce")
    out["confidence"] = pd.to_numeric(out["confidence"], errors="coerce")
    return out


def get_frame(key: str, scope: str) -> pd.DataFrame:
    """Dataset rows + the chosen model's saved predictions + extracted fields."""
    pred_path = RESULTS / f"predictions_{key}.csv"
    return _frame_cached(key, scope, _mtime(pred_path), _mtime(DATA / "supplier_messages.csv")).copy()


# --- CSV upload -------------------------------------------------------------------
def parse_upload(raw: bytes):
    """Parse an uploaded CSV of supplier messages -> (DataFrame[id, message], warnings).

    Raises ValueError with a user-friendly message for unusable files."""
    warnings: list[str] = []
    if not raw or not raw.strip():
        raise ValueError("The uploaded file is empty.")
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=enc, dtype=str, keep_default_na=False)
            if enc == "latin-1":
                warnings.append("File was not UTF-8; it was read as Latin-1.")
            break
        except UnicodeDecodeError:
            continue
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise ValueError(f"Could not read the file as CSV ({exc}).") from exc
    else:  # pragma: no cover
        raise ValueError("Could not decode the file.")
    if df.shape[1] == 0 or len(df) == 0:
        raise ValueError("The CSV has no data rows.")
    cols = {c.strip().lower(): c for c in df.columns}
    col = next((cols[n] for n in ("message", "text", "supplier_message", "body") if n in cols), None)
    if col is None:
        if df.shape[1] == 1:
            col = df.columns[0]
            warnings.append(f"No 'message' column found; using the only column '{col}'.")
        else:
            raise ValueError("Could not find a 'message' column. Columns found: " + ", ".join(map(str, df.columns)))
    id_col = next((cols[n] for n in ("message_id", "id") if n in cols), None)
    out = pd.DataFrame({
        "id": df[id_col] if id_col else [f"row{i + 1}" for i in range(len(df))],
        "message": df[col].astype(str).str.strip(),
    })
    before = len(out)
    out = out[out["message"] != ""]
    if len(out) < before:
        warnings.append(f"{before - len(out)} empty row(s) were skipped.")
    if out.empty:
        raise ValueError("All rows in the message column are empty.")
    if len(out) > MAX_UPLOAD_ROWS:
        warnings.append(f"Only the first {MAX_UPLOAD_ROWS} of {len(out)} rows are analysed.")
        out = out.head(MAX_UPLOAD_ROWS)
    long = out["message"].str.len() > MAX_MESSAGE_CHARS
    if long.any():
        warnings.append(f"{int(long.sum())} message(s) longer than {MAX_MESSAGE_CHARS} characters were truncated.")
        out["message"] = out["message"].str.slice(0, MAX_MESSAGE_CHARS)
    return out.reset_index(drop=True), warnings
