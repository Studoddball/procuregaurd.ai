"""Inter-annotator agreement for the Indian-English test set.

    python -m evaluation.annotator_agreement annotator_A.csv [annotator_B.csv]

Each annotator file is a copy of data/indian_test_set_for_annotators.csv with the label column
filled in (Firm / Conditional / No Commitment). The script reports, for every pair among
{author, A, B}: raw agreement and Cohen's kappa, plus the messages where people disagree.
Disagreements should be discussed against data/LABELLING_GUIDE.md and resolved into one final
label (write it into data/indian_test_set.csv `commitment_status`; keep the original in git history).
"""
from __future__ import annotations

import sys
from itertools import combinations

import pandas as pd

from evaluation.common import DATA, LABELS


def cohen_kappa(a, b, labels=LABELS) -> float:
    a, b = list(a), list(b)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def read_annotator(path: str) -> pd.Series:
    df = pd.read_csv(path, keep_default_na=False)
    label_col = next(c for c in df.columns if c.lower().startswith("your_label") or c.lower() in ("label", "reviewer_label"))
    lab = df[label_col].astype(str).str.strip()
    lab = lab.replace({"firm": "Firm", "conditional": "Conditional", "no commitment": "No Commitment",
                       "none": "No Commitment", "no": "No Commitment"})
    bad = sorted(set(lab) - set(LABELS))
    if bad:
        raise SystemExit(f"{path}: unexpected labels {bad} (blank rows must be filled first)")
    return pd.Series(lab.values, index=df["message_id"].values)


def main(paths: list[str]):
    author = pd.read_csv(DATA / "indian_test_set.csv", keep_default_na=False).set_index("message_id")["commitment_status"]
    raters = {"author": author}
    for i, p in enumerate(paths):
        raters[f"annotator_{'AB'[i]}"] = read_annotator(p).reindex(author.index)
    for (n1, r1), (n2, r2) in combinations(raters.items(), 2):
        k = cohen_kappa(r1, r2)
        agree = float((r1.values == r2.values).mean())
        print(f"{n1} vs {n2}: agreement {agree:.1%}, Cohen's kappa {k:.3f}")
    names = list(raters)
    df = pd.DataFrame(raters)
    dis = df[df.nunique(axis=1) > 1]
    msgs = pd.read_csv(DATA / "indian_test_set.csv", keep_default_na=False).set_index("message_id")["message"]
    print(f"\n{len(dis)} message(s) with any disagreement:")
    for mid, row in dis.iterrows():
        print(mid, dict(row), "|", msgs[mid][:110])


if __name__ == "__main__":
    if not 1 <= len(sys.argv) - 1 <= 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
