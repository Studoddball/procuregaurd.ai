"""Page 6 - Recommendations (decision support only)."""
import pandas as pd
import streamlit as st

from utils.config import COLORS, DISPLAY, LABELS, RECOMMENDATION, RISK_INDICATOR
from utils.ui import badge, context, disclaimer_box, page_header, show_df, source_caption

page_header("Recommendations", "Suggested procurement follow-up for each commitment type")
ctx = context()
df = ctx.df
source_caption(ctx)
disclaimer_box()
st.write("")

counts = df["pred_label"].value_counts()
cols = st.columns(3)
for col, lab in zip(cols, LABELS):
    with col:
        with st.container(border=True):
            st.markdown(badge(lab), unsafe_allow_html=True)
            st.markdown(f"#### {RISK_INDICATOR[lab]}")
            st.write(RECOMMENDATION[lab])
            st.caption(f"{int(counts.get(lab, 0))} message(s) in the current view")

st.subheader("Follow-up list")
pick = st.multiselect("Show classes", LABELS, default=["Conditional", "No Commitment"], format_func=lambda k: DISPLAY[k])
v = df[df["pred_label"].isin(pick)].copy()
if v.empty:
    st.info("No messages in the selected classes.")
    st.stop()


def follow_up(r):
    base = RECOMMENDATION[r["pred_label"]]
    if r["pred_label"] == "Conditional" and r["x_conditions"] != "Not specified":
        return f"{base} Ask about: {r['x_conditions']}."
    if r["pred_label"] == "Firm" and r["x_timeline"] != "Not specified":
        return f"{base} Promised: {r['x_timeline']}."
    return base


v["follow"] = v.apply(follow_up, axis=1)
out = pd.DataFrame({
    "ID": v["message_id"], "Supplier": v["supplier_name"], "Received": v["received_date"].dt.date,
    "Predicted": v["pred_label"].map(DISPLAY), "Risk indicator": v["pred_label"].map(RISK_INDICATOR),
    "Suggested follow-up": v["follow"], "Message": v["message"].str.slice(0, 180),
}).sort_values(["Risk indicator", "Received"])
show_df(out)
st.download_button("Download follow-up list (CSV)", out.to_csv(index=False).encode("utf-8"),
                   file_name="procurement_follow_up.csv", mime="text/csv")
st.caption("Suggestions come from a fixed mapping (class → action) plus extracted fields. "
           "They do not consider supplier history, contract terms or urgency.")
