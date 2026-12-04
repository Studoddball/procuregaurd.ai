"""Text preprocessing used by the ML models, and sentence scoping used by rules
and information extraction.

Design notes (negation-safe preprocessing)
  * The usual NLP stop-word lists remove words such as "not", "no", "only", "if",
    "unless", "may" - exactly the words that separate a firm promise from a hedge.
    Our stop-word list therefore keeps negations, modals and condition words.
  * Numbers are replaced by <num> for ML so "within 7 days" and "within 10 days"
    look alike. Reference codes such as PO-48213 become <ref>.
  * Pure Python (regex) - no NLTK / spaCy download needed.
"""
from __future__ import annotations

import re

# --- contractions / number words -------------------------------------------------
_CONTRACTIONS = [
    (r"\bcan't\b", "cannot"), (r"\bcannot\b", "cannot"), (r"\bwon't\b", "will not"),
    (r"\bdon't\b", "do not"), (r"\bdoesn't\b", "does not"), (r"\bdidn't\b", "did not"),
    (r"\bisn't\b", "is not"), (r"\baren't\b", "are not"), (r"\bwasn't\b", "was not"),
    (r"\bhaven't\b", "have not"), (r"\bhasn't\b", "has not"), (r"\bwouldn't\b", "would not"),
    (r"\bshouldn't\b", "should not"), (r"\bcouldn't\b", "could not"), (r"\bwe're\b", "we are"),
    (r"\bi'm\b", "i am"), (r"\bwe'll\b", "we will"), (r"\bi'll\b", "i will"),
    (r"\bwe've\b", "we have"), (r"\bit's\b", "it is"), (r"\bn't\b", " not"),
]
NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
}
_REF = re.compile(r"\b[A-Za-z]{2,5}-?\d{3,}\b")  # PO-48213, INV2291
_URL_EMAIL = re.compile(r"\S+@\S+|https?://\S+")

# Stop words that are SAFE to drop: negations, modals, conditions are deliberately NOT here.
STOPWORDS = frozenset("""
the a an of to in on at for from by with and or as is are was were be been being this that these those
it its we our us you your i my me they their them he she his her which who whom there here also so
very just than then such do does did have has had
""".split())
# words that must never be removed
PROTECTED = frozenset("""
not no cannot never nor if unless only once provided subject depending depends until after
may might could should would can will shall must
""".split())
assert not (STOPWORDS & PROTECTED)

_TOKEN = re.compile(r"<num>|<ref>|[a-z]+|\d+")


def normalize(text: str, mask_numbers: bool = False) -> str:
    """Lower-case, expand contractions, mask codes/URLs, tidy whitespace."""
    t = str(text or "")
    t = _URL_EMAIL.sub(" ", t)
    t = _REF.sub(" <ref> ", t)
    t = t.lower().replace("’", "'")
    for pat, rep in _CONTRACTIONS:
        t = re.sub(pat, rep, t)
    if mask_numbers:
        t = re.sub(r"\d[\d,]*", " <num> ", t)
    t = re.sub(r"[^\w<>\s\-']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def tokenize(text: str, mask_numbers: bool = True, remove_stopwords: bool = False):
    toks = _TOKEN.findall(normalize(text, mask_numbers=mask_numbers))
    if remove_stopwords:
        toks = [w for w in toks if w not in STOPWORDS]
    return toks


_NUMWORD_TOKENS = {w for w in NUMBER_WORDS if w not in ("a", "an")}


def preprocess_for_ml(text: str, remove_stopwords: bool = False) -> str:
    """normalise -> mask digits and number words as <num> -> tokenise (-> drop safe stop words)."""
    toks = tokenize(text, mask_numbers=True, remove_stopwords=remove_stopwords)
    return " ".join("<num>" if t in _NUMWORD_TOKENS else t for t in toks)


# --- sentence scoping -------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")
# a sentence is "about delivery" if it mentions one of these
DELIVERY_WORDS = re.compile(
    r"deliver|dispatch|despatch|\bship|arriv|\breach|suppl(?:y|ied|ying)|consignment|lead time|"
    r"\bdock\b|cargo|truck|transit|land at|at your|with you|\bleave\b|left our|\bsend\b|\bsent\b",
    re.I,
)
# a following sentence that refers back to the delivery sentence is kept in scope
FOLLOW_ON = re.compile(
    r"^\W*(?:however|but|though|although|this|that|it|these|those|otherwise|"
    r"please note (?:that )?(?:this|that|the above|it)|kindly note (?:that )?(?:this|that|it))\b",
    re.I,
)


def split_sentences(text: str):
    """Return [(start, end, sentence)] preserving character offsets."""
    out, pos = [], 0
    text = str(text or "")
    for m in _SENT_SPLIT.finditer(text):
        seg = text[pos:m.start()]
        if seg.strip():
            out.append((pos, m.start(), seg))
        pos = m.end()
    seg = text[pos:]
    if seg.strip():
        out.append((pos, len(text), seg))
    return out


# fallback when no sentence mentions delivery explicitly: use sentences with a time expression
TIME_EXPR = re.compile(
    r"\b(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty)\s*"
    r"(?:-|to)?\s*(?:\d+\s*)?(?:working\s+|business\s+)?(?:hours?|days?|weeks?|months?)\b|\bnext week\b|\btomorrow\b",
    re.I)


def delivery_scope(text: str):
    """Sentences that talk about delivery (+ follow-on sentences that refer back).

    If no sentence mentions delivery words, falls back to sentences containing a time
    expression ("expected within 5 working days ..."). Returns [(start, end, sentence)]."""
    sents = split_sentences(text)
    keep = set()
    for i, (_, _, s) in enumerate(sents):
        if DELIVERY_WORDS.search(s):
            keep.add(i)
            if i + 1 < len(sents) and FOLLOW_ON.match(sents[i + 1][2]):
                keep.add(i + 1)
    if not keep:
        for i, (_, _, s) in enumerate(sents):
            if TIME_EXPR.search(s):
                keep.add(i)
    return [sents[i] for i in sorted(keep)]
