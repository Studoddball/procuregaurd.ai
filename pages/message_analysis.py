"""Page 2 - Supplier Message Analysis (paste text or upload CSV)."""
import pandas as pd
import streamlit as st

from models import registry
from utils.analysis import analyse, results_table
from utils.config import DISPLAY, MAX_MESSAGE_CHARS
from utils.data_access import parse_upload
from utils.ui import disclaimer_box, page_header, render_analysis_card, show_df

page_header("Supplier Message Analysis", "Paste a supplier message or upload a CSV - get the commitment type, evidence and next step")

EXAMPLES = {
    "Firm (from the project brief)": "We confirm that the material will be delivered within five working days.",
    "Conditional (from the project brief)": "We expect to deliver the components within seven days, subject to stock availability.",
    "No commitment (from the project brief)": "We are currently checking material availability and will update you shortly.",
    "Information extraction example": "We can dispatch 200 units within ten days after receiving the advance payment.",
}


def _load_example():
    st.session_state["msg_text"] = EXAMPLES[st.session_state["example_choice"]]


status = registry.live_status()
live = [k for k, (ok, _) in status.items() if ok]

left, right = st.columns([3, 2], gap="large")
with left:
    st.text_area("Supplier message", key="msg_text", height=150,
                 placeholder="Paste a supplier email or sentence here…")
    ex_col, btn_col = st.columns([3, 1])
    ex_col.selectbox("Try an example", list(EXAMPLES), key="example_choice", label_visibility="collapsed")
    btn_col.button("Load example", on_click=_load_example)
    upload = st.file_uploader("…or upload a CSV with a 'message' column (max 1000 rows)", type=["csv"])
with right:
    model_key = st.selectbox("Model", live, format_func=registry.model_label, key="analysis_model")
    compare = st.checkbox("Also compare all available models (pasted message only)")
    for k, (ok, why) in status.items():
        if not ok:
            st.caption(f"⚪ {registry.model_label(k)}: {why}")
    run = st.button("Analyse", type="primary")

if run:
    texts, ids, notes = [], [], []
    try:
        if upload is not None:
            df_up, notes = parse_upload(upload.getvalue())
            texts, ids = df_up["message"].tolist(), df_up["id"].tolist()
        else:
            raw = (st.session_state.get("msg_text") or "").strip()
            if not raw:
                st.warning("Please paste a message or upload a CSV first.")
            else:
                if len(raw) > MAX_MESSAGE_CHARS:
                    notes.append(f"Message truncated to {MAX_MESSAGE_CHARS} characters.")
                    raw = raw[:MAX_MESSAGE_CHARS]
                texts, ids = [raw], ["pasted"]
    except ValueError as exc:
        st.error(str(exc))
    if texts:
        try:
            with st.spinner("Analysing…"):
                res = analyse(model_key, texts)
                cmp_rows = []
                if compare and upload is None:
                    for k in live:
                        p = registry.predict(k, texts)[0]
                        cmp_rows.append({"Model": registry.model_label(k), "Prediction": DISPLAY[p["label"]],
                                         "Confidence": "n/a" if p.get("confidence") is None else f"{p['confidence']:.1%}"})
            st.session_state["analysis"] = dict(texts=texts, ids=ids, res=res, notes=notes, model=model_key, cmp=cmp_rows)
        except Exception as exc:  # model/file problems must not crash the page
            st.session_state.pop("analysis", None)
            st.error(f"Analysis failed: {exc}")

a = st.session_state.get("analysis")
if a:
    for n in a["notes"]:
        st.info(n)
    if a["cmp"]:
        st.subheader("Model comparison on this message")
        show_df(pd.DataFrame(a["cmp"]))
        st.caption("Different models can disagree - that is exactly what the Model Performance page studies.")
    name = registry.model_label(a["model"])
    st.subheader(f"Results · {name}")
    if len(a["texts"]) == 1:
        render_analysis_card(a["texts"][0], *a["res"][0])
    else:
        table = results_table(a["ids"], a["texts"], a["res"], name)
        counts = table["predicted_class"].value_counts()
        st.write(" · ".join(f"**{k}:** {v}" for k, v in counts.items()))
        show_df(table)
        st.download_button("Download results (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name="procureguard_results.csv", mime="text/csv")
        st.subheader("Detailed cards (first 10)")
        for i, (t, r) in enumerate(zip(a["texts"][:10], a["res"][:10])):
            with st.expander(f"{a['ids'][i]} · {DISPLAY[r[0]['label']]}", expanded=(i == 0)):
                render_analysis_card(t, *r)
    disclaimer_box()
