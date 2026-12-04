"""Compute every reported number from the saved prediction files.

    python -m evaluation.run_evaluation

Reads  results/predictions_<model>.csv  (rule_based, tfidf, transformer if present)
Writes results/metrics.json  and  results/EVALUATION_REPORT.md

Nothing here is typed in by hand: the app's Model Performance page only reads metrics.json.
"""
from __future__ import annotations

import datetime as dt
import json
import re

import pandas as pd

from evaluation.common import LABELS, RESULTS, load_all, load_main
from evaluation.metrics import bootstrap_ci, classification_metrics
from extraction.extractor import NS, apply_class, extract
from models.registry import MODEL_KEYS, model_label
SPLITS = ["train", "val", "test", "challenge", "indian"]


def _tok(s):
    return re.findall(r"[a-z0-9]+", str(s).lower())


def _f1(a, b):
    a, b = _tok(a), _tok(b)
    if not a or not b:
        return 0.0
    common = sum(min(a.count(w), b.count(w)) for w in set(a))
    if not common:
        return 0.0
    p, r = common / len(a), common / len(b)
    return 2 * p * r / (p + r)


def extraction_eval(df: pd.DataFrame) -> dict:
    """Evaluate the extractor using the GOLD class (isolates extraction quality from classification)."""
    out = {}
    for split in ["val", "test", "challenge", "indian"]:
        sub = df[df.split == split]
        acc = {"timeline": [], "delivery_date": [], "condition_category": [], "supplier_from_signature": [], "quantity": [], "product": [], "evidence_token_f1": []}
        for _, r in sub.iterrows():
            ex = apply_class(extract(r.message), r.commitment_status)
            acc["timeline"].append(ex.timeline.lower() == str(r.delivery_timeline).lower())
            acc["delivery_date"].append(ex.delivery_date.lower() == str(r.delivery_date).lower())
            if r.commitment_status == "Conditional":
                got = ex.conditions[0]["category"] if ex.conditions else "None"
                acc["condition_category"].append(got == r.condition)
            if r.supplier_name not in ("Challenge sample", "Indian test sample") and r.supplier_name in r.message:
                acc["supplier_from_signature"].append(ex.supplier == r.supplier_name)
            if r.quantity != "":
                acc["quantity"].append(ex.quantity.lower() == str(r.quantity).lower())
                acc["product"].append(ex.product.lower() == str(r["product"]).lower())
                acc["evidence_token_f1"].append(_f1(ex.evidence, r.evidence))
        out[split] = {k: dict(value=float(sum(v) / len(v)), n=len(v)) for k, v in acc.items() if v}
    return out


def main():
    df = load_all()
    meta = df.set_index("message_id")
    metrics = dict(
        generated_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        labels=LABELS,
        dataset=dict(
            counts={s: {l: int(((df.split == s) & (df.commitment_status == l)).sum()) for l in LABELS} for s in SPLITS},
        ),
        models={},
    )
    for key in MODEL_KEYS:
        path = RESULTS / f"predictions_{key}.csv"
        if not path.exists():
            continue
        p = pd.read_csv(path, keep_default_na=False)
        entry = dict(label=model_label(key), splits={}, ci={}, errors={})
        for s in SPLITS:
            sub = p[p.split == s]
            if sub.empty:
                continue
            entry["splits"][s] = classification_metrics(sub.true_label, sub.pred_label)
            if s in ("test", "challenge", "indian"):
                entry["ci"][s] = bootstrap_ci(sub.true_label, sub.pred_label)
                err = sub[sub.true_label != sub.pred_label]
                entry["errors"][s] = [
                    dict(message_id=r.message_id, message=meta.loc[r.message_id, "message"],
                         true_label=r.true_label, pred_label=r.pred_label,
                         confidence=(None if r.confidence == "" else float(r.confidence)), details=r.details)
                    for r in err.itertuples()
                ]
        metrics["models"][key] = entry
    metrics["extraction"] = extraction_eval(df)
    grid = RESULTS / "tfidf_grid.csv"
    if grid.exists():
        metrics["tfidf_grid_top10"] = pd.read_csv(grid).head(10).to_dict(orient="records")
    extra = {}
    for key in MODEL_KEYS:
        g = RESULTS / f"grid_{key}.csv"
        if g.exists() and key in metrics["models"]:
            extra[key] = pd.read_csv(g).head(3).to_dict(orient="records")
    if extra:
        metrics["extra_grids_top3"] = extra
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS / "EVALUATION_REPORT.md").write_text(render_report(metrics))
    print("wrote results/metrics.json and results/EVALUATION_REPORT.md")
    for key, e in metrics["models"].items():
        for s in ("test", "challenge", "indian"):
            if s in e["splits"]:
                m = e["splits"][s]
                print(f"{e['label']:<34} {s:<10} n={m['n']:<3} acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} "
                      f"FP(firm)={m['fp_firm']} FN(firm)={m['fn_firm']}")


def render_report(m: dict) -> str:
    L = []
    L.append("# ProcureGuard AI - Evaluation Report (auto-generated)\n")
    L.append(f"Generated: {m['generated_at']}. All numbers below are computed from `results/predictions_*.csv`.\n")
    L.append("**Read first:** the main dataset is synthetic and template-generated; labels are assigned by "
             "construction and have not been independently annotated. The 'challenge' (40) and 'indian' (120) "
             "sets were written message-by-message, never used for training or tuning, and are better "
             "indicators of generalisation - but they are author-written (not real supplier emails), the "
             "'indian' set has a single annotator so far, and the author also wrote the rules. "
             "See README 'Limitations' and data/INDIAN_TEST_SET_CARD.md.\n")
    L.append("## Data\n")
    L.append("| Split | " + " | ".join(LABELS) + " | Total |\n|---|" + "---|" * (len(LABELS) + 1))
    for s, c in m["dataset"]["counts"].items():
        L.append(f"| {s} | " + " | ".join(str(c[l]) for l in LABELS) + f" | {sum(c.values())} |")
    for split, title in [("test", "Held-out test split (template groups never seen in training)"),
                         ("indian", "Independently written Indian-English test set (never used for training or tuning)"),
                         ("challenge", "Hand-written challenge set (never used for training or tuning)"),
                         ("val", "Validation split (used for model selection - optimistic)")]:
        rows = [(k, e) for k, e in m["models"].items() if split in e["splits"]]
        if not rows:
            continue
        L.append(f"\n## {title}\n")
        L.append("| Model | n | Accuracy | Macro-P | Macro-R | Macro-F1 | 95% CI macro-F1 | FP (not-firm called firm) | FN (firm missed) |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for k, e in rows:
            s = e["splits"][split]
            ci = e["ci"].get(split, {}).get("macro_f1")
            cis = f"{ci[0]:.3f}-{ci[1]:.3f}" if ci else "-"
            L.append(f"| {e['label']} | {s['n']} | {s['accuracy']:.3f} | {s['macro_precision']:.3f} | {s['macro_recall']:.3f} | "
                     f"{s['macro_f1']:.3f} | {cis} | {s['fp_firm']} | {s['fn_firm']} |")
        for k, e in rows:
            s = e["splits"][split]
            L.append(f"\n**{e['label']} - confusion matrix ({split}; rows = true, columns = predicted)**\n")
            L.append("| true \\ pred | " + " | ".join(LABELS) + " |\n|---|---|---|---|")
            for lab, row in zip(LABELS, s["confusion"]):
                L.append(f"| {lab} | " + " | ".join(str(x) for x in row) + " |")
    L.append("\n## Information extraction (gold class used, so classification errors do not leak in)\n")
    L.append("| Field | " + " | ".join(m["extraction"].keys()) + " |\n|---|" + "---|" * len(m["extraction"]))
    fields = ["timeline", "delivery_date", "condition_category", "supplier_from_signature", "quantity", "product", "evidence_token_f1"]
    for f in fields:
        cells = []
        for s in m["extraction"]:
            v = m["extraction"][s].get(f)
            cells.append(f"{v['value']:.3f} (n={v['n']})" if v else "-")
        L.append(f"| {f} | " + " | ".join(cells) + " |")
    L.append("\n_Extraction rules were tuned on train/val of the original 500 messages only; test, challenge and indian sets are untouched._\n")
    return "\n".join(L)


if __name__ == "__main__":
    main()
