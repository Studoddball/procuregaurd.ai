"""Page 1 - Overview dashboard."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.config import COLORS, DISPLAY, LABELS, TEAL
from utils.ui import context, kpi_row, page_header, show_chart, show_df, source_caption, style_fig

page_header("Overview", "Supplier communication overview - commitments detected by NLP")
ctx = context()
df = ctx.df
source_caption(ctx)

n = len(df)
counts = df["pred_label"].value_counts().reindex(LABELS).fillna(0).astype(int)
risk = int(counts["Conditional"] + counts["No Commitment"])
kpi_row([
    ("Messages analysed", f"{n}", "synthetic dataset", "#172B4D"),
    ("Firm commitments", f"{counts['Firm']}", f"{counts['Firm'] / n:.0%} of messages" if n else "", COLORS["Firm"]),
    ("Conditional", f"{counts['Conditional']}", f"{counts['Conditional'] / n:.0%} of messages" if n else "", COLORS["Conditional"]),
    ("No commitment", f"{counts['No Commitment']}", f"{counts['No Commitment'] / n:.0%} of messages" if n else "", COLORS["No Commitment"]),
    ("Potential delivery risks", f"{risk}", "conditional + no commitment", "#3B82A0"),
])
st.write("")

left, right = st.columns([2, 3])
with left:
    fig = go.Figure(go.Pie(
        labels=[DISPLAY[l] for l in LABELS], values=[int(counts[l]) for l in LABELS], hole=0.58,
        marker=dict(colors=[COLORS[l] for l in LABELS], line=dict(color="white", width=2)),
        textinfo="value+percent", sort=False))
    fig.update_layout(title="Commitment distribution")
    show_chart(style_fig(fig, 360))
with right:
    d = df.dropna(subset=["received_date"]).copy()
    d["month"] = d["received_date"].dt.to_period("M").astype(str)
    m = d.groupby(["month", "pred_label"]).size().reset_index(name="messages")
    m["Class"] = m["pred_label"].map(DISPLAY)
    fig2 = px.bar(m, x="month", y="messages", color="Class", barmode="stack",
                  color_discrete_map={DISPLAY[k]: v for k, v in COLORS.items()},
                  category_orders={"Class": [DISPLAY[l] for l in LABELS]},
                  title="Messages received per month (synthetic dates)")
    fig2.update_traces(marker_line_color="white", marker_line_width=2)
    fig2.update_layout(xaxis_title=None, yaxis_title="messages")
    show_chart(style_fig(fig2, 360))

st.subheader("Recent analysed messages")
recent = df.sort_values("received_date", ascending=False).head(10)
view = pd.DataFrame({
    "Received": recent["received_date"].dt.date,
    "Supplier": recent["supplier_name"],
    "Predicted": recent["pred_label"].map(DISPLAY),
    "Timeline": recent["x_timeline"].where(recent["x_timeline"] != "Not specified", recent["x_date"]),
    "Message": recent["message"].str.slice(0, 160),
})
show_df(view)
with st.expander("How the KPIs are defined"):
    st.markdown(
        "- **Messages analysed** = rows of `data/supplier_messages.csv` in the chosen scope.\n"
        "- **Firm / Conditional / No commitment** = the class predicted by the model selected in the sidebar.\n"
        "- **Potential delivery risks** = messages predicted *Conditional* or *No Commitment*. "
        "This is a simple count, not a risk score.\n"
        "- With scope *All messages*, TF-IDF and transformer predictions on training messages are "
        "optimistic; use *Held-out test split only* for an honest view."
    )
