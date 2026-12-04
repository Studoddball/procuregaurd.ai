import io

import pandas as pd
import pytest

from fake_streamlit import run_page
from utils.config import ROOT
from utils.data_access import get_frame, parse_upload, timeline_to_days

DATA = pd.read_csv(ROOT / "data" / "supplier_messages.csv", keep_default_na=False)


# ---------- dataset integrity ----------
def test_no_template_group_crosses_splits():
    g = DATA.groupby("template_group")["split"].nunique()
    assert (g == 1).all()


def test_no_duplicate_messages_and_valid_labels():
    assert not DATA["message"].duplicated().any()
    assert set(DATA["commitment_status"]) == {"Firm", "Conditional", "No Commitment"}
    assert set(DATA["split"]) == {"train", "val", "test"}


def test_challenge_set_not_in_training_data():
    ch = pd.read_csv(ROOT / "data" / "challenge_set.csv", keep_default_na=False)
    assert not set(ch["message"]) & set(DATA["message"])


def test_indian_test_set_is_independent_and_complete():
    ind = pd.read_csv(ROOT / "data" / "indian_test_set.csv", keep_default_na=False)
    ch = pd.read_csv(ROOT / "data" / "challenge_set.csv", keep_default_na=False)
    assert len(ind) == 120 and ind["commitment_status"].value_counts().eq(40).all()
    assert set(ind["split"]) == {"indian"}
    assert not set(ind["message"]) & set(DATA["message"])      # never in the main dataset
    assert not set(ind["message"]) & set(ch["message"])
    assert not ind["message"].duplicated().any()
    assert (ind["second_annotator_label"] == "").all()          # to be filled in by teammates
    # no near-duplicates of training messages (word 3-gram Jaccard)
    import re

    def grams(t):
        w = re.findall(r"[a-z0-9]+", t.lower())
        return {tuple(w[i:i + 3]) for i in range(max(1, len(w) - 2))}
    tr = [grams(m) for m in DATA[DATA["split"] == "train"]["message"]]
    worst = max(max(len(g & h) / len(g | h) for h in tr) for g in map(grams, ind["message"]))
    assert worst < 0.5


def test_v1_archive_is_prefix_of_current_dataset():
    v1 = pd.read_csv(ROOT / "data" / "supplier_messages_v1.csv", keep_default_na=False)
    assert DATA.iloc[:len(v1)].reset_index(drop=True).equals(v1)


# ---------- upload parsing ----------
def test_parse_upload_ok():
    df, w = parse_upload(b"message_id,message\nA1,We confirm delivery in 3 days.\nA2,\nA3,Will update soon\n")
    assert list(df["id"]) == ["A1", "A3"] and any("empty row" in x for x in w)


@pytest.mark.parametrize("raw", [b"", b"   \n", b"message\n", b"a,b\n1,2\n"])
def test_parse_upload_rejects_bad_files(raw):
    with pytest.raises(ValueError):
        parse_upload(raw)


def test_parse_upload_single_column_and_latin1():
    df, w = parse_upload("text\ncaf\xe9 delivery\n".encode("latin-1"))
    assert len(df) == 1 and w


def test_timeline_to_days():
    assert timeline_to_days("2 weeks") == 14 and timeline_to_days("10-12 days") == 11 and timeline_to_days("Not specified") is None


# ---------- saved predictions -> frame ----------
@pytest.mark.parametrize("key", ["rule_based", "tfidf", "naive_bayes", "random_forest", "grad_boost", "mlp"])
def test_frame_has_predictions_and_extraction(key):
    f = get_frame(key, "All messages in the dataset")
    assert len(f) == len(DATA) and f["pred_label"].notna().all() and "x_timeline" in f
    t = get_frame(key, "Held-out test split only")
    assert set(t["split"]) == {"test"}


# ---------- pages run end-to-end against the real data (fake Streamlit) ----------
PAGES = ["overview", "classification", "risk_analytics", "model_performance", "recommendations", "message_analysis"]


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("scope", ["All messages in the dataset", "Held-out test split only"])
@pytest.mark.parametrize("model", ["rule_based", "tfidf"])
def test_pages_run(page, scope, model):
    st = run_page(f"pages/{page}.py", state={"active_model": model, "scope": scope})
    assert st.error.call_count == 0


def test_analysis_pasted_text_all_models():
    for m in ["rule_based", "tfidf"]:
        st = run_page("pages/message_analysis.py", buttons={"Analyse"}, text="We expect to deliver in 7 days, subject to stock.",
                      state={"analysis_model": m})
        assert st.error.call_count == 0 and "analysis" in st.session_state
        assert st.session_state["analysis"]["res"][0][0]["label"] == "Conditional"


def test_analysis_empty_text_warns_not_crashes():
    st = run_page("pages/message_analysis.py", buttons={"Analyse"}, text="   ")
    assert st.warning.call_count == 1 and "analysis" not in st.session_state


def test_analysis_csv_upload():
    from fake_streamlit import FakeUpload
    csv = b"message\nWe confirm delivery within 3 days.\nWe will revert shortly.\n"
    st = run_page("pages/message_analysis.py", buttons={"Analyse"}, upload=FakeUpload(csv))
    assert st.error.call_count == 0 and len(st.session_state["analysis"]["res"]) == 2
    assert st.download_button.call_count == 1


def test_analysis_bad_csv_shows_error():
    from fake_streamlit import FakeUpload
    st = run_page("pages/message_analysis.py", buttons={"Analyse"}, upload=FakeUpload(b"a,b\n1,2\n"))
    assert st.error.call_count == 1


@pytest.mark.parametrize("key", ["transformer", "xlmr", "lstm", "cnn"])
def test_torch_models_listed_unavailable_not_faked(key):
    from models import registry
    ok, why = registry.live_status()[key]
    assert not ok and why  # no trained model in this repo snapshot -> must say so
    assert not registry.has_predictions(key)


def test_app_entrypoint_runs():
    st = run_page("app.py", state={})
    assert st.error.call_count == 0 and st.set_page_config.call_count == 1
