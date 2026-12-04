"""Page 3 - Commitment Classification table with filters and message review."""
import pandas as pd
import streamlit as st

from extraction.extractor import apply_class, extract
from utils.config import DISPLAY, LABELS
from utils.ui import context, page_header, render_analysis_card, show_df, source_caption

page_header("Commitment Classification", "Review every analysed supplier message")
ctx = context()
df = ctx.df
source_caption(ctx)

f1, f2, f3 = st.columns([2, 2, 2])
classes = f1.multiselect("Predicted class", LABELS, default=LABELS, format_func=lambda k: DISPLAY[k])
suppliers = f2.multiselect("Supplier", sorted(df["supplier_name"].unique()))
query = f3.text_input("Search text in message", placeholder="e.g. customs, advance payment, 10 days")
only_diff = st.checkbox("Only messages where the prediction differs from the dataset label (by construction)")

v = df[df["pred_label"].isin(classes)]
if suppliers:
    v = v[v["supplier_name"].isin(suppliers)]
if query.strip():
    v = v[v["message"].str.contains(query.strip(), case=False, regex=False)]
if only_diff:
    v = v[v["pred_label"] != v["commitment_status"]]

st.write(f"**{len(v)}** of {len(df)} messages shown")
if v.empty:
    st.info("No messages match the current filters.")
    st.stop()

table = pd.DataFrame({
    "ID": v["message_id"], "Supplier": v["supplier_name"], "Received": v["received_date"].dt.date,
    "Predicted": v["pred_label"].map(DISPLAY), "Dataset label": v["commitment_status"].map(DISPLAY),
    "Confidence": v["confidence"].map(lambda x: "n/a" if pd.isna(x) else f"{x:.0%}"),
    "Timeline": v["x_timeline"], "Date": v["x_date"], "Condition": v["x_conditions"],
    "Message": v["message"],
})
show_df(table)
st.download_button("Download filtered table (CSV)", table.to_csv(index=False).encode("utf-8"),
                   file_name="classified_messages.csv", mime="text/csv")

st.subheader("Review a message")
ids = v["message_id"].tolist()
pick = st.selectbox("Message", ids, format_func=lambda i: f"{i} · {DISPLAY[v.set_index('message_id').loc[i, 'pred_label']]}")
row = v.set_index("message_id").loc[pick]
pred = dict(label=row["pred_label"], confidence=None if pd.isna(row["confidence"]) else float(row["confidence"]))
ex = apply_class(extract(row["message"]), row["pred_label"])
st.caption(f"Supplier record: {row['supplier_name']} · dataset label (by construction): {DISPLAY[row['commitment_status']]}")
render_analysis_card(row["message"], pred, ex)
