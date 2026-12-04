"""Rule-based information extraction (shared by all three classifiers).

Extracts: supplier, product, quantity, action, delivery duration, delivery date,
conditions and evidence spans. Nothing is invented - when a field cannot be found it
is returned as "Not specified".

Delivery duration / date / conditions are only searched inside the *delivery scope*
(sentences about delivery), so "we will revert within two days" is not mistaken for a
delivery time. The app additionally hides timeline/conditions when the predicted class
is "No Commitment" (nothing was promised), see `apply_class`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from preprocessing.text import NUMBER_WORDS, delivery_scope

NS = "Not specified"

_NUM = r"(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty)"
_UNIT = r"(?:working\s+days?|business\s+days?|calendar\s+days?|days?|hours?|hrs?|weeks?|months?)"
RANGE_RE = re.compile(rf"\b({_NUM})\s*(?:-|–|to)\s*({_NUM})\s+({_UNIT})\b", re.I)
SINGLE_RE = re.compile(rf"\b({_NUM})\s+({_UNIT})\b", re.I)
REL_RE = re.compile(r"\b(tomorrow|next week|next month|end of (?:this|next) (?:week|month)|this week)\b", re.I)
_MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DATE_RE1 = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTHS})\b(?:,?\s+(\d{{4}}))?")
DATE_RE2 = re.compile(rf"\b({_MONTHS})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?")

COND_CUE = re.compile(
    r"\b(subject to|depend(?:s|ing)? (?:up)?on|provided(?: that)?|if|unless|once|only after|only if|as soon as|"
    r"as long as|contingent (?:up)?on|conditional (?:up)?on|in case(?: of)?|in the event(?: of)?|after(?!\s+(?:dispatch|shipping|the po|po\b|the order|order)))\s+"
    r"([^.,;:]+)", re.I)
COND_CUE_TAIL = re.compile(r"\b(weather permitting)\b", re.I)

COND_CATEGORIES = [  # order matters: first match wins
    ("Raw material supply", r"raw material|steel (?:supply|coil)|supply of (?:steel|raw)"),
    ("Customs clearance", r"customs|port clear"),
    ("Advance payment", r"advance|payment"),
    ("Transport availability", r"transport|freight|carrier|truck|logistic|vessel|forwarder|shipping line|strike"),
    ("Weather", r"weather|rain|monsoon|storm"),
    ("Quality inspection", r"inspection|quality"),
    ("Customer approval", r"approv|sample|drawing|sign-?off|po confirmation|release"),
    ("Production capacity", r"capacity|machine|slot|tooling|breakdown"),
    ("Stock availability", r"stock|material|availab|replenish"),
]
_COND_CATS = [(n, re.compile(p, re.I)) for n, p in COND_CATEGORIES]

_STOP_NP = {
    "will", "shall", "are", "is", "was", "were", "can", "could", "may", "might", "should", "within",
    "in", "by", "on", "at", "from", "have", "has", "had", "to", "for", "and", "as", "order", "shipment",
    "consignment", "delivery", "dispatch", "so", "that", "but", "if", "once", "after", "which", "be",
    "would", "must", "with", "right", "now", "today", "yet", "soon", "required", "when", "until", "unless", "left", "leave", "arrive", "reach", "ship", "deliver", "supply",
}
_GENERIC_NP = {"delivery", "date", "schedule", "order", "goods", "items", "quantity", "lot", "entire", "timeline",
               "plan", "details", "update", "the", "your", "our", "this", "it", "required"}
_BLOCK_NP = {"price", "po", "payment", "date", "quality", "inspection", "weather", "stock", "approval",
             "capacity", "sample", "previous", "drawings", "drawing", "customs", "clearance", "availability", "quantity", "schedule", "update", "plan"}
_UNITS = r"(?:units|pieces|pcs|sets|nos|kg|tonnes|tons|boxes|cartons|lots|bags|rolls|metres|meters)"
_TIMEWORD = re.compile(rf"^(?:{_UNIT}|{_MONTHS}|%)", re.I)
QTY_RE = re.compile(rf"(?<![\w#\-/.,])(\d{{1,3}}(?:,\d{{3}})+|\d+)\s+(?:({_UNITS})\b\s*(?:of\s+)?)?(?=([A-Za-z]))")
ACTION_RE = re.compile(r"\b(deliver|dispatch|despatch|ship|supply)\w*", re.I)
ACTION_MAP = {"deliver": "Deliver", "dispatch": "Dispatch", "despatch": "Dispatch", "ship": "Ship", "supply": "Supply"}
SIGN_RE = re.compile(
    r"(?i:regards|thanks|thank you|sincerely|cheers|best wishes|yours faithfully)[,.]?\s+([A-Z][A-Za-z&.\- ]{2,45})\s*$")
FROM_RE = re.compile(r"(?:^|\n)\s*from:\s*([A-Z][A-Za-z&.\- ]{2,45})", re.I)


def _num(tok: str) -> int:
    tok = tok.lower()
    return int(tok) if tok.isdigit() else NUMBER_WORDS[tok]


def _canon_unit(u: str) -> str:
    u = re.sub(r"\s+", " ", u.lower()).strip()
    u = {"hr": "hour", "hrs": "hours", "business day": "working day", "business days": "working days"}.get(u, u)
    return u


def _canon_duration(n1: int, n2: int | None, unit: str) -> str:
    unit = _canon_unit(unit)
    base = unit.rstrip("s")
    plural = n2 is not None or n1 != 1
    unit = base + ("s" if plural else "")
    return f"{n1}-{n2} {unit}" if n2 is not None else f"{n1} {unit}"


def find_timeline(text: str, scope=None):
    """Return (canonical_text, (start, end)) of the first delivery duration, or (NS, None)."""
    scope = delivery_scope(text) if scope is None else scope
    for start, end, sent in scope:
        m = RANGE_RE.search(sent)
        if m and not (m.group(1).lower() in ("a", "an") or m.group(2).lower() in ("a", "an")):
            return _canon_duration(_num(m.group(1)), _num(m.group(2)), m.group(3)), (start + m.start(), start + m.end())
        m = SINGLE_RE.search(sent)
        if m:
            return _canon_duration(_num(m.group(1)), None, m.group(2)), (start + m.start(), start + m.end())
    for start, end, sent in scope:
        m = REL_RE.search(sent)
        if m:
            return m.group(1).lower(), (start + m.start(), start + m.end())
    return NS, None


def find_date(text: str, scope=None):
    scope = delivery_scope(text) if scope is None else scope
    for start, end, sent in scope:
        m = DATE_RE1.search(sent)
        if m:
            return m.group(0).strip(), (start + m.start(), start + m.end())
        m = DATE_RE2.search(sent)
        if m:
            return m.group(0).strip(), (start + m.start(), start + m.end())
    return NS, None


def categorize_condition(phrase: str) -> str:
    for name, pat in _COND_CATS:
        if pat.search(phrase):
            return name
    return "Other condition"


def find_conditions(text: str, scope=None):
    """List of dicts: category, phrase, span (character offsets in text)."""
    scope = delivery_scope(text) if scope is None else scope
    found = []
    for start, end, sent in scope:
        for m in COND_CUE.finditer(sent):
            phrase = m.group(0).strip()
            found.append(dict(category=categorize_condition(phrase), phrase=phrase,
                              span=(start + m.start(), start + m.start() + len(phrase))))
        for m in COND_CUE_TAIL.finditer(sent):
            found.append(dict(category="Weather", phrase=m.group(0),
                              span=(start + m.start(), start + m.end())))
    # keep one entry per category (first occurrence)
    seen, out = set(), []
    for c in found:
        if c["category"] not in seen:
            seen.add(c["category"])
            out.append(c)
    return out


def _take_np(text: str, pos: int, max_words: int = 4):
    words, spans = [], []
    for m in re.finditer(r"[A-Za-z0-9][\w\-]*", text[pos:]):
        w = m.group(0)
        between = text[pos + (spans[-1][1] if spans else 0): pos + m.start()]
        if between and re.search(r"[.,;:!?]", between):
            break
        if w.lower() in _STOP_NP or w.lower() == "of" and words:
            break
        words.append(w)
        spans.append((m.start(), m.end()))
        if len(words) >= max_words:
            break
    return words


def find_quantity_product(text: str, scope=None):
    """Return (quantity, product, qty_span, product_span)."""
    scope = delivery_scope(text) if scope is None else scope
    whole = [(a, b, s) for a, b, s in __import__("preprocessing.text", fromlist=["x"]).split_sentences(text)]
    hay = list(scope) + [w for w in whole if w not in scope]   # delivery sentences first
    for start, end, sent in hay:
        for m in QTY_RE.finditer(sent):
            nxt = sent[m.end():m.end() + 12]
            if _TIMEWORD.match(nxt) or re.match(r"to\s+\d", nxt, re.I):
                continue
            if re.search(rf"{_MONTHS}\s+$", sent[:m.start()]):   # a year such as "December 2026"
                continue
            qty = m.group(1) + (f" {m.group(2)}" if m.group(2) else "")
            words = _take_np(sent, m.end())
            prod = " ".join(words).strip()
            if prod and prod.lower() not in _GENERIC_NP:
                return qty, prod, (start + m.start(), start + m.end()), None
            return qty, NS, (start + m.start(), start + m.end()), None
    for start, end, sent in hay:
        for pat in (
            r"\b(?:delivery|dispatch|supply|shipment|consignment|order|quantity|availability|periods?|times?) of (?:the |your )?",
            r"\b(?:of|for|about|on) the ",
            r"\bthe ",
        ):
            for m in re.finditer(pat, sent, re.I):
                words = _take_np(sent, m.end())
                prod = " ".join(words).strip()
                if (prod and prod.split()[0].lower() not in _GENERIC_NP and len(prod) > 2
                        and not ({w.lower() for w in prod.split()} & _BLOCK_NP)):
                    return NS, prod, None, (start + m.end(), start + m.end() + len(prod))
    return NS, NS, None, None


def find_action(text: str, scope=None):
    scope = delivery_scope(text) if scope is None else scope
    for start, end, sent in scope:
        m = ACTION_RE.search(sent)
        if m:
            return ACTION_MAP[m.group(1).lower()]
    return NS


def find_supplier(text: str) -> str:
    m = SIGN_RE.search(str(text or "").strip())
    if m:
        return m.group(1).strip()
    m = FROM_RE.search(str(text or ""))
    return m.group(1).strip() if m else NS


@dataclass
class Extraction:
    supplier: str = NS
    product: str = NS
    quantity: str = NS
    action: str = NS
    timeline: str = NS
    delivery_date: str = NS
    conditions: list = field(default_factory=list)
    evidence: str = NS
    evidence_spans: list = field(default_factory=list)   # delivery sentences
    highlight_spans: list = field(default_factory=list)  # (start, end, kind)

    @property
    def condition_text(self) -> str:
        return "; ".join(c["category"] for c in self.conditions) if self.conditions else NS


def extract(text: str) -> Extraction:
    text = str(text or "")
    scope = delivery_scope(text)
    tl, tl_span = find_timeline(text, scope)
    dt_, dt_span = find_date(text, scope)
    conds = find_conditions(text, scope)
    qty, prod, q_span, p_span = find_quantity_product(text, scope)
    ex = Extraction(
        supplier=find_supplier(text), product=prod, quantity=qty, action=find_action(text, scope),
        timeline=tl, delivery_date=dt_, conditions=conds,
        evidence=" ".join(s.strip() for _, _, s in scope) if scope else NS,
        evidence_spans=[(a, b) for a, b, _ in scope],
    )
    hl = [(a, b, "evidence") for a, b, _ in scope]
    if tl_span:
        hl.append((*tl_span, "timeline"))
    if dt_span:
        hl.append((*dt_span, "date"))
    for c in conds:
        hl.append((*c["span"], "condition"))
    if q_span:
        hl.append((*q_span, "quantity"))
    ex.highlight_spans = hl
    return ex


def apply_class(ex: Extraction, label: str) -> Extraction:
    """Hide delivery details when nothing was promised; hide conditions unless conditional."""
    if label == "No Commitment":
        ex.timeline, ex.delivery_date = NS, NS
        ex.conditions = []
        ex.highlight_spans = [h for h in ex.highlight_spans if h[2] not in ("timeline", "date", "condition")]
    elif label == "Firm":
        ex.conditions = []
        ex.highlight_spans = [h for h in ex.highlight_spans if h[2] != "condition"]
    return ex
