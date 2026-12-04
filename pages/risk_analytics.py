"""Page 4 - Risk analytics (distributions only - no supplier ranking or risk scores)."""
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.config import COLORS, DISPLAY, LABELS
from utils.ui import context, page_header, show_chart, show_df, source_caption, style_fig

page_header("Risk Analytics", "Where do commitments weaken? Distributions of predicted categories, reasons and timelines")
ctx = context()
df = ctx.df
source_caption(ctx)
CMAP = {DISPLAY[k]: v for k, v in COLORS.items()}
ORDER = {"Class": [DISPLAY[l] for l in LABELS]}

c1, c2 = st.columns(2)
with c1:
    d = df["pred_label"].value_counts().reindex(LABELS).fillna(0).reset_index()
    d.columns = ["pred_label", "messages"]
    d["Class"] = d["pred_label"].map(DISPLAY)
    fig = px.bar(d, x="Class", y="messages", color="Class", color_discrete_map=CMAP, text="messages",
                 category_orders=ORDER, title="Distribution of predicted commitment categories")
    fig.update_layout(showlegend=False, xaxis_title=None)
    fig.update_traces(textposition="outside")
    show_chart(style_fig(fig))
with c2:
    cond = df[(df["pred_label"] == "Conditional") & (df["x_conditions"] != "Not specified")]
    if cond.empty:
        st.info("No conditional messages with an identifiable condition in this scope.")
    else:
        r = cond["x_condition_main"].value_counts().reset_index()
        r.columns = ["Condition", "messages"]
        fig = px.bar(r.sort_values("messages"), x="messages", y="Condition", orientation="h", text="messages",
                     title="Common reasons for conditional commitments", color_discrete_sequence=["#E0A030"])
        fig.update_traces(textposition="outside")
        fig.update_layout(yaxis_title=None)
        show_chart(style_fig(fig))
        st.caption("Condition = first condition phrase found by the extractor (rule-based).")

st.subheader("Supplier-wise commitment summary")
sup = df.groupby(["supplier_name", "pred_label"]).size().unstack(fill_value=0).reindex(columns=LABELS, fill_value=0)
sup["Total"] = sup.sum(axis=1)
sup = sup.sort_index()
sl = sup.reset_index().melt(id_vars=["supplier_name", "Total"], value_vars=LABELS, var_name="pred_label", value_name="messages")
sl["Class"] = sl["pred_label"].map(DISPLAY)
fig = px.bar(sl, y="supplier_name", x="messages", color="Class", orientation="h", barmode="stack",
             color_discrete_map=CMAP, category_orders={**ORDER, "supplier_name": sorted(sup.index, reverse=True)},
             title="Messages per supplier by predicted category (alphabetical, not a ranking)")
fig.update_traces(marker_line_color="white", marker_line_width=2)
fig.update_layout(yaxis_title=None)
show_chart(style_fig(fig, 420))
show_df(sup.rename(columns=DISPLAY).reset_index().rename(columns={"supplier_name": "Supplier"}))
st.caption("Counts only. Supplier names are fictional and each has few messages, so no ranking or risk score "
           "is shown - that would need a documented methodology and far more data.")

c3, c4 = st.columns(2)
with c3:
    t = df[df["pred_label"].isin(["Firm", "Conditional"]) & df["timeline_days"].notna()]
    if t.empty:
        st.info("No delivery durations extracted in this scope.")
    else:
        fig = px.histogram(t, x="timeline_days", color=t["pred_label"].map(DISPLAY), nbins=14, barmode="stack",
                           color_discrete_map=CMAP, title="Delivery timeline distribution (extracted durations)",
                           labels={"timeline_days": "days (approx.)", "color": "Class"})
        fig.update_traces(marker_line_color="white", marker_line_width=1)
        fig.update_layout(legend_title_text="Class")
        show_chart(style_fig(fig))
        st.caption("Weeks ×7, months ×30, working days ×7/5, ranges use the midpoint; dates are excluded.")
with c4:
    d = df.dropna(subset=["received_date"]).copy()
    d["month"] = d["received_date"].dt.to_period("M").astype(str)
    g = d.groupby("month")["pred_label"].apply(lambda s: (s != "Firm").mean()).reset_index(name="share")
    n = d.groupby("month").size().reset_index(name="n")
    g = g.merge(n, on="month")
    fig = px.line(g, x="month", y="share", markers=True, hover_data=["n"],
                  title="Share of messages that are NOT a firm commitment, by month",
                  labels={"share": "share of messages"}, color_discrete_sequence=["#172B4D"])
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    show_chart(style_fig(fig))
    st.caption("Received dates in this dataset are randomly generated, so this chart shows the *method*, "
               "not a real trend. With real data it would show whether supplier language is getting weaker.")
