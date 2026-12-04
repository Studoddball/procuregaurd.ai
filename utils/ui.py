"""Streamlit UI helpers: theme CSS, KPI cards, badges, evidence highlighting, chart styling."""
from __future__ import annotations

import html
from types import SimpleNamespace

import streamlit as st

from models.registry import model_label
from preprocessing.text import preprocess_for_ml
from utils.config import (APP_SUBTITLE, APP_TITLE, COLORS, DISCLAIMER, DISPLAY, ICON, NAVY, RECOMMENDATION,
                          RISK_INDICATOR, SCOPES, TEAL)
from utils.data_access import available_prediction_keys, get_frame

CSS = f"""
<style>
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }}
h1, h2, h3 {{ color: {NAVY}; letter-spacing: -0.01em; }}
[data-testid="stSidebar"] {{ background: #F3F6F8; border-right: 1px solid #E1E7EC; }}
.pg-hero {{ background: {NAVY}; color: #fff; border-radius: 12px; padding: 20px 26px; margin-bottom: 18px;
            border-bottom: 4px solid {TEAL}; }}
.pg-hero .t {{ font-size: 1.55rem; font-weight: 700; margin: 0; }}
.pg-hero .s {{ font-size: .95rem; color: #BFD3E0; margin-top: 4px; }}
.kpi {{ background: #fff; border: 1px solid #E1E7EC; border-left: 5px solid var(--c, {TEAL}); border-radius: 10px;
        padding: 14px 16px; height: 100%; box-shadow: 0 1px 2px rgba(23,43,77,.05); }}
.kpi .l {{ font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: #5B6B7B; font-weight: 600; }}
.kpi .v {{ font-size: 2rem; font-weight: 700; color: {NAVY}; line-height: 1.15; }}
.kpi .n {{ font-size: .8rem; color: #5B6B7B; }}
.badge {{ display: inline-block; padding: 3px 11px; border-radius: 999px; font-weight: 600; font-size: .82rem;
          color: #fff; background: var(--c, {TEAL}); }}
.badge.amber {{ color: #3a2a00; }}
.card {{ background: #fff; border: 1px solid #E1E7EC; border-radius: 12px; padding: 18px 20px; margin-bottom: 14px; }}
.msgbox {{ background: #F8FAFB; border: 1px solid #E1E7EC; border-radius: 8px; padding: 12px 14px; line-height: 1.7;
           color: {NAVY}; }}
.hl-evidence {{ background: #E3F4F3; }}
.hl-timeline, .hl-date {{ background: #D4E6F1; font-weight: 700; }}
.hl-condition {{ background: #FBE7B5; text-decoration: underline; text-decoration-style: wavy; text-decoration-color: #B8860B; }}
.hl-quantity {{ border-bottom: 2px solid {NAVY}; font-weight: 600; }}
.field {{ margin-bottom: 8px; }}
.field .k {{ font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; color: #5B6B7B; font-weight: 600; }}
.field .v {{ font-size: 1rem; color: {NAVY}; font-weight: 600; }}
.disclaimer {{ background: #FFF8E6; border: 1px solid #F0D58A; border-radius: 8px; padding: 10px 14px; color: #5a4300; }}
.legend {{ font-size: .8rem; color: #5B6B7B; margin-top: 6px; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = ""):
    st.markdown(
        f'<div class="pg-hero"><div class="t">{html.escape(title)}</div>'
        f'<div class="s">{html.escape(subtitle or APP_SUBTITLE)}</div></div>',
        unsafe_allow_html=True,
    )


def kpi_html(label: str, value, note: str = "", color: str = TEAL) -> str:
    return (f'<div class="kpi" style="--c:{color}"><div class="l">{html.escape(str(label))}</div>'
            f'<div class="v">{html.escape(str(value))}</div><div class="n">{html.escape(str(note))}</div></div>')


def kpi_row(items):
    """items: list of (label, value, note, color)."""
    cols = st.columns(len(items))
    for col, (label, value, note, color) in zip(cols, items):
        col.markdown(kpi_html(label, value, note, color), unsafe_allow_html=True)


def badge(label: str) -> str:
    cls = "badge amber" if label == "Conditional" else "badge"
    return (f'<span class="{cls}" style="--c:{COLORS.get(label, TEAL)}">'
            f'{ICON.get(label, "")} {html.escape(DISPLAY.get(label, label))}</span>')


def field_html(k: str, v: str) -> str:
    return f'<div class="field"><div class="k">{html.escape(k)}</div><div class="v">{html.escape(str(v))}</div></div>'


def highlight_html(text: str, spans) -> str:
    """Escape `text` and wrap highlighted character spans. spans: [(start, end, kind)]."""
    text = str(text)
    order = ["evidence", "quantity", "timeline", "date", "condition"]
    kind = [None] * len(text)
    for want in order:
        for a, b, k in spans:
            if k == want:
                for i in range(max(0, a), min(len(text), b)):
                    kind[i] = k
    out, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and kind[j] == kind[i]:
            j += 1
        seg = html.escape(text[i:j]).replace("\n", "<br>")
        out.append(f'<span class="hl-{kind[i]}">{seg}</span>' if kind[i] else seg)
        i = j
    return "".join(out)


HIGHLIGHT_LEGEND = (
    '<div class="legend"><span class="hl-evidence">&nbsp;delivery evidence&nbsp;</span> '
    '<span class="hl-timeline">&nbsp;timeline / date&nbsp;</span> '
    '<span class="hl-condition">&nbsp;condition&nbsp;</span> '
    '<span class="hl-quantity">quantity</span></div>'
)


def show_chart(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True)


def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def style_fig(fig, height: int = 340):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
        font=dict(color=NAVY, size=13), legend=dict(orientation="h", y=-0.2, x=0),
        title=dict(font=dict(size=15)),
    )
    return fig


def context():
    """Active model + data scope chosen in the sidebar -> predictions frame."""
    keys = available_prediction_keys()
    if not keys:
        st.error("No prediction files found. Run `python -m evaluation.run_baselines` first (see README).")
        st.stop()
    key = st.session_state.get("active_model", keys[0])
    if key not in keys:
        key = keys[0]
    scope = st.session_state.get("scope", SCOPES[0])
    return SimpleNamespace(key=key, scope=scope, label=model_label(key), df=get_frame(key, scope))


def source_caption(ctx):
    st.caption(
        f"Predictions by **{ctx.label}** on {len(ctx.df)} synthetic supplier messages "
        f"({ctx.scope.lower()}). Synthetic data - not real company communications."
    )


def disclaimer_box():
    st.markdown(f'<div class="disclaimer">⚠️ {html.escape(DISCLAIMER)}</div>', unsafe_allow_html=True)


def confidence_text(pred: dict) -> str:
    if pred.get("confidence") is not None:
        return f"{pred['confidence'] * 100:.1f}% (model probability)"
    if pred.get("margin") is not None:
        return f"Not available for a linear SVM (decision margin {pred['margin']:.2f})"
    if pred.get("rules") is not None:
        return "Not applicable - rule-based (see matched rules)"
    return "Not available"


def render_analysis_card(text: str, pred: dict, ex, model_key: str = ""):
    """Full result card for one analysed message. `ex` is an already class-adjusted Extraction."""
    with st.container(border=True):
        _card_body(text, pred, ex)


def _card_body(text: str, pred: dict, ex):
    label = pred["label"]
    top = st.columns([2, 3])
    top[0].markdown("**Predicted commitment**<br>" + badge(label), unsafe_allow_html=True)
    top[1].markdown(field_html("Confidence", confidence_text(pred)), unsafe_allow_html=True)
    st.markdown("**Original message (evidence highlighted)**")
    st.markdown(f'<div class="msgbox">{highlight_html(text, ex.highlight_spans)}</div>' + HIGHLIGHT_LEGEND,
                unsafe_allow_html=True)
    c = st.columns(4)
    c[0].markdown(field_html("Delivery timeline", ex.timeline), unsafe_allow_html=True)
    c[1].markdown(field_html("Delivery date", ex.delivery_date), unsafe_allow_html=True)
    c[2].markdown(field_html("Quantity", ex.quantity), unsafe_allow_html=True)
    c[3].markdown(field_html("Product / material", ex.product), unsafe_allow_html=True)
    d = st.columns(4)
    d[0].markdown(field_html("Action", ex.action), unsafe_allow_html=True)
    d[1].markdown(field_html("Supplier (from signature)", ex.supplier), unsafe_allow_html=True)
    d[2].markdown(field_html("Condition(s)", ex.condition_text), unsafe_allow_html=True)
    d[3].markdown(field_html("Risk indicator", RISK_INDICATOR[label]), unsafe_allow_html=True)
    st.markdown(field_html("Suggested procurement action", RECOMMENDATION[label]), unsafe_allow_html=True)
    if ex.conditions:
        st.caption("Condition text found: " + " | ".join(f"“{x['phrase']}”" for x in ex.conditions))
    with st.expander("Why this prediction? (explanation and preprocessing)"):
        if pred.get("explanation"):
            st.write("**Matched rules:** " + pred["explanation"])
        if pred.get("top_terms"):
            st.write("**Terms that pushed the model towards this class:** "
                     + ", ".join(f"`{t}`" for t, _ in pred["top_terms"]))
        if pred.get("probabilities"):
            st.write("**Class probabilities:** " + ", ".join(
                f"{DISPLAY.get(k, k)} {v * 100:.1f}%" for k, v in pred["probabilities"].items()))
        st.write("**Preprocessed text (used by the TF-IDF model):**")
        st.code(preprocess_for_ml(text), language=None)
