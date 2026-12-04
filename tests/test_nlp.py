import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from evaluation.metrics import LABELS, bootstrap_ci, classification_metrics
from extraction.extractor import NS, apply_class, extract
from models import rule_based
from preprocessing.text import normalize, preprocess_for_ml, split_sentences, tokenize


# ---------- preprocessing ----------
def test_normalize_expands_contractions_and_masks_refs():
    assert "cannot" in normalize("We can't confirm")
    assert "<ref>" in normalize("See PO-48213 for details")


def test_negations_and_conditions_survive_stopword_removal():
    toks = tokenize("We will not deliver unless payment is received only if approved",
                    remove_stopwords=True)
    for w in ("not", "unless", "only", "if", "will"):
        assert w in toks


def test_numbers_masked_for_ml():
    assert preprocess_for_ml("within 7 days") == preprocess_for_ml("within seven days")
    assert "<num>" in preprocess_for_ml("within 12 days")


def test_sentence_split_keeps_offsets():
    t = "We will ship. However, this is subject to stock."
    s = split_sentences(t)
    assert len(s) == 2 and t[s[1][0]:s[1][1]].startswith("However")


# ---------- rule-based (examples from the project brief) ----------
@pytest.mark.parametrize("text,label", [
    ("We confirm that the material will be delivered within five working days.", "Firm"),
    ("We expect to deliver the components within seven days, subject to stock availability.", "Conditional"),
    ("We are currently checking material availability and will update you shortly.", "No Commitment"),
    ("We can dispatch 200 units within ten days after receiving the advance payment.", "Conditional"),
    ("We cannot confirm the delivery date at this stage.", "No Commitment"),
    ("We cannot guarantee delivery within 7 days unless the advance payment is received.", "Conditional"),
    ("Stock is available, and we confirm dispatch within 3 days.", "Firm"),
    ("", "No Commitment"),
])
def test_rule_based_examples(text, label):
    assert rule_based.classify(text).label == label


def test_rule_based_returns_rules_not_probability():
    out = rule_based.predict(["We confirm delivery in 3 days."])[0]
    assert out["confidence"] is None and out["rules"]


# ---------- extraction (never invents values) ----------
def test_brief_extraction_example():
    ex = apply_class(extract("We can dispatch 200 units within ten days after receiving the advance payment."), "Conditional")
    assert ex.quantity == "200 units" and ex.timeline == "10 days" and ex.action == "Dispatch"
    assert ex.conditions and ex.conditions[0]["category"] == "Advance payment"


def test_not_specified_when_missing():
    ex = extract("Thanks for your email.")
    assert ex.timeline == NS and ex.delivery_date == NS and ex.quantity == NS and ex.product == NS and ex.supplier == NS


def test_update_time_is_not_delivery_time():
    ex = apply_class(extract("We are checking with production and will revert within two days."), "No Commitment")
    assert ex.timeline == NS


def test_dates_ranges_and_refs():
    assert extract("Delivery will be on 12 December 2026.").delivery_date == "12 December 2026"
    assert extract("We will deliver within 10-12 days.").timeline == "10-12 days"
    assert extract("PO-48213: we will deliver within 5 working days.").quantity == NS


def test_supplier_from_signature():
    assert extract("We will deliver in 3 days. Regards, Nova Castings Ltd").supplier == "Nova Castings Ltd"


# ---------- metrics agree with scikit-learn ----------
def test_metrics_match_sklearn():
    yt = ["Firm", "Firm", "Conditional", "No Commitment", "Conditional", "Firm", "No Commitment", "Conditional"]
    yp = ["Firm", "Conditional", "Conditional", "No Commitment", "Firm", "Firm", "Conditional", "Conditional"]
    m = classification_metrics(yt, yp)
    assert m["accuracy"] == pytest.approx(accuracy_score(yt, yp))
    assert m["macro_f1"] == pytest.approx(f1_score(yt, yp, average="macro", labels=LABELS))
    assert m["macro_precision"] == pytest.approx(precision_score(yt, yp, average="macro", labels=LABELS))
    assert m["macro_recall"] == pytest.approx(recall_score(yt, yp, average="macro", labels=LABELS))
    assert m["confusion"] == confusion_matrix(yt, yp, labels=LABELS).tolist()
    assert m["fp_firm"] == 1 and m["fn_firm"] == 1 and m["conditional_called_firm"] == 1


def test_bootstrap_ci_contains_point_estimate():
    yt = ["Firm", "Conditional", "No Commitment"] * 20
    yp = list(yt); yp[0] = "Conditional"
    ci = bootstrap_ci(yt, yp, n_boot=300)
    m = classification_metrics(yt, yp)
    assert ci["macro_f1"][0] <= m["macro_f1"] <= ci["macro_f1"][1]
