"""Page 5 - Model performance. Reads results/metrics.json only (never invents numbers)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from models import registry
from utils.config import DISPLAY, LABELS, TEAL
from utils.data_access import load_metrics
from utils.ui import page_header, show_chart, show_df, style_fig

page_header("Model Performance", "Rule-based, classical ML, neural networks and transformers - same data, same labels")
m = load_metrics()
if not m:
    st.warning("No evaluation results yet. Run `python -m evaluation.run_baselines` then "
               "`python -m evaluation.run_evaluation` (see README).")
    st.stop()

ALL = registry.MODEL_KEYS
present = [k for k in ALL if k in m["models"]]
missing = [k for k in ALL if k not in m["models"]]
st.caption(f"Results generated {m['generated_at']} from saved predictions. Every number on this page is read from "
           "`results/metrics.json`.")
if missing:
    st.info("**Not run yet: " + ", ".join(registry.model_label(k) for k in missing) + ".** No results are shown for these because "
            "none exist. The PyTorch models (BiLSTM, TextCNN, DistilBERT, XLM-RoBERTa) are trained with the Colab notebook "
            "(`notebooks/train_neural_models_colab.ipynb`); then run `python -m evaluation.run_evaluation` and refresh this page.")

_cnt = m.get("dataset", {}).get("counts", {})
_n = lambda s: sum(_cnt.get(s, {}).values())  # noqa: E731
SPLIT_NAMES = {
    "test": f"Test split - unseen template groups (n={_n('test')})",
    "indian": f"Indian-English test set - written independently, never trained on (n={_n('indian')})",
    "challenge": f"Challenge set - {_n('challenge')} hand-written messages",
    "val": "Validation split - used to choose settings (optimistic)",
}
split = st.radio("Evaluation set", list(SPLIT_NAMES), format_func=lambda s: SPLIT_NAMES[s], horizontal=True)
avail = [k for k in present if split in m["models"][k]["splits"]]

rows = []
for k in avail:
    s = m["models"][k]["splits"][split]
    ci = m["models"][k]["ci"].get(split, {}).get("macro_f1")
    rows.append({
        "Model": m["models"][k]["label"], "n": s["n"], "Accuracy": s["accuracy"], "Precision (macro)": s["macro_precision"],
        "Recall (macro)": s["macro_recall"], "Macro F1": s["macro_f1"],
        "95% CI (macro F1)": f"{ci[0]:.3f} – {ci[1]:.3f}" if ci else "-",
        "False positives (not-firm called firm)": s["fp_firm"], "False negatives (firm missed)": s["fn_firm"],
    })
for k in missing:
    rows.append({"Model": registry.model_label(k) + " (not run)", "n": None, "Accuracy": None, "Precision (macro)": None,
                 "Recall (macro)": None, "Macro F1": None, "95% CI (macro F1)": "-",
                 "False positives (not-firm called firm)": None, "False negatives (firm missed)": None})
tbl = pd.DataFrame(rows)
fmt = {c: "{:.3f}" for c in ["Accuracy", "Precision (macro)", "Recall (macro)", "Macro F1"]}
try:
    st.dataframe(tbl.style.format(fmt, na_rep="-"), hide_index=True, width="stretch")
except TypeError:
    st.dataframe(tbl.style.format(fmt, na_rep="-"), hide_index=True, use_container_width=True)

if avail:
    fig = go.Figure()
    for k in avail:
        s = m["models"][k]["splits"][split]
        ci = m["models"][k]["ci"].get(split, {}).get("macro_f1", [s["macro_f1"], s["macro_f1"]])
        fig.add_bar(x=[m["models"][k]["label"]], y=[s["macro_f1"]], text=[f"{s['macro_f1']:.3f}"], textposition="outside",
                    error_y=dict(type="data", symmetric=False, array=[max(0, ci[1] - s["macro_f1"])],
                                 arrayminus=[max(0, s["macro_f1"] - ci[0])]),
                    marker_color=TEAL, showlegend=False)
    fig.update_layout(title="Macro F1 with 95% bootstrap interval", yaxis=dict(range=[0, 1.12], title="macro F1"))
    fig.update_xaxes(tickangle=-25)
    show_chart(style_fig(fig, 420))
    st.caption("Intervals resample messages. Messages from the same template are not independent, "
               "so the true uncertainty is larger than shown. Differences of a few points are not meaningful.")

st.subheader("Confusion matrices")
if avail:
    for chunk in [avail[i:i + 3] for i in range(0, len(avail), 3)]:
      cols = st.columns(3)
      for col, k in zip(cols, chunk):
        s = m["models"][k]["splits"][split]
        fig = px.imshow(s["confusion"], x=[DISPLAY[l] for l in LABELS], y=[DISPLAY[l] for l in LABELS], text_auto=True,
                        color_continuous_scale=[[0, "#FFFFFF"], [1, TEAL]], aspect="auto",
                        labels=dict(x="Predicted", y="True"), title=m["models"][k]["label"])
        fig.update_coloraxes(showscale=False)
        fig.update_xaxes(side="bottom")
        with col:
            show_chart(style_fig(fig, 330))
    st.caption("Rows = true class, columns = predicted class. Diagonal = correct.")

st.subheader("What matters to a buyer: false positives and false negatives")
st.markdown(
    "- **False positive** = a conditional / no-commitment message classified as **Firm** → the buyer trusts a promise that was never made.\n"
    "- **False negative** = a real firm promise that the model missed → extra follow-up work, but little risk."
)
if avail:
    fp = pd.DataFrame([{
        "Model": m["models"][k]["label"],
        "Conditional called Firm": m["models"][k]["splits"][split]["conditional_called_firm"],
        "All false positives": m["models"][k]["splits"][split]["fp_firm"],
        "False-positive rate (of non-firm)": f"{m['models'][k]['splits'][split]['fp_firm_rate']:.1%}",
        "False negatives": m["models"][k]["splits"][split]["fn_firm"],
        "False-negative rate (of firm)": f"{m['models'][k]['splits'][split]['fn_firm_rate']:.1%}",
    } for k in avail])
    show_df(fp)

st.subheader("Per-class precision, recall and F1")
if avail:
    pc = []
    for k in avail:
        for lab in LABELS:
            c = m["models"][k]["splits"][split]["per_class"][lab]
            pc.append({"Model": m["models"][k]["label"], "Class": DISPLAY[lab], "Precision": c["precision"],
                       "Recall": c["recall"], "F1": c["f1"], "Support": c["support"]})
    try:
        st.dataframe(pd.DataFrame(pc).style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}),
                     hide_index=True, width="stretch")
    except TypeError:
        st.dataframe(pd.DataFrame(pc).style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}),
                     hide_index=True, use_container_width=True)

st.subheader("Sample incorrect predictions")
err_models = [k for k in present if split in m["models"][k]["errors"]]
if not err_models:
    st.info("Error samples are stored for the test and challenge sets only.")
else:
    pick = st.selectbox("Model", err_models, format_func=lambda k: m["models"][k]["label"])
    errs = m["models"][pick]["errors"][split]
    if not errs:
        st.success("No errors for this model on this set.")
    else:
        e = pd.DataFrame(errs)
        e["True"] = e["true_label"].map(DISPLAY)
        e["Predicted"] = e["pred_label"].map(DISPLAY)
        e["Confidence"] = e["confidence"].map(lambda x: "n/a" if x is None or pd.isna(x) else f"{x:.0%}")
        show_df(e[["message_id", "True", "Predicted", "Confidence", "details", "message"]].rename(
            columns={"message_id": "ID", "details": "Rules fired"}))
        st.caption(f"{len(errs)} error(s). Risky ones are where the prediction is *Firm* but the truth is not.")

st.subheader("Information extraction accuracy (rule-based extractor)")
ex = m.get("extraction", {})
if ex:
    names = {"timeline": "Delivery timeline", "delivery_date": "Delivery date", "condition_category": "Condition category", "supplier_from_signature": "Supplier (from signature)",
             "quantity": "Quantity", "product": "Product", "evidence_token_f1": "Evidence (token F1)"}
    tab = []
    for f, nm in names.items():
        r = {"Field": nm}
        for s in ("val", "test", "challenge", "indian"):
            v = ex.get(s, {}).get(f)
            r[s] = f"{v['value']:.1%} (n={v['n']})" if v else "-"
        tab.append(r)
    show_df(pd.DataFrame(tab).rename(columns={"val": "Validation", "test": "Test", "challenge": "Challenge", "indian": "Indian set"}))
    st.caption("Measured with the dataset's true class so classification errors do not leak in. "
               "Extraction rules were tuned on train/validation only.")

if m.get("tfidf_grid_top10"):
    with st.expander("TF-IDF + linear model selection: top 10 settings by validation macro-F1"):
        show_df(pd.DataFrame(m["tfidf_grid_top10"]))
for _k, _rows in (m.get("extra_grids_top3") or {}).items():
    with st.expander(f"{registry.model_label(_k)}: top 3 settings by validation macro-F1"):
        show_df(pd.DataFrame(_rows))

with st.expander("How to read these results (limitations)", expanded=False):
    st.markdown(
        "- The dataset is **synthetic and template-generated**; labels were assigned by construction, not by independent annotators.\n"
        "- **Test split** = whole template groups never seen in training - harder than a random split but still the same writing style.\n"
        "- The **rule-based** system was written by the same author as the templates, so its test score is flattering. "
        "The **Indian-English** and **challenge** sets were written message by message and never used for training or tuning, "
        "so they are better generalisation checks - but they are still author-written (not real supplier emails), "
        "and the Indian set has only one annotator so far.\n"
        "- Every model is tuned the same way: a small grid scored on the validation split only, one fixed random seed (no averaging over seeds). "
        "The PyTorch LSTM / CNN learn their word vectors from scratch on ~1,100 messages, so they are expected to need more data than the pretrained transformers.\n"
        "- Small samples (n=40 and n=120) mean large uncertainty. Do not claim one model is better on a gap of a few points.\n"
        "- No real company data were used."
    )
