"""Approach 1 - Rule-based NLP (IF-THEN rules).

How it works
  1. Split the message into sentences and keep only those about delivery
     (plus a follow-on sentence such as "However, this is subject to ...").
  2. Classify each kept sentence with ordered IF-THEN rules:
        R1  explicit non-commitment (cannot confirm / will revert / no date yet ...)  -> No Commitment
        R2  explicit condition  (subject to / if / once / unless / provided ...)      -> Conditional
        R3  hedge / uncertainty (expect to / try / may / likely / approximately ...)   -> Conditional
        R4  firm cue (confirm / guarantee / will deliver / without fail ...)           -> Firm
        R5  default                                                                    -> No Commitment
     Negation matters: "cannot guarantee" is a hedge (R3), "cannot confirm" is a
     non-commitment (R1), "no conditions attached" is NOT a condition.
  3. Combine sentence labels with the priority  Conditional > Firm > No Commitment,
     because one hedge anywhere in the delivery text weakens the promise.

The rules were developed by looking at the TRAIN and VALIDATION splits only.
There is no probability: the model returns the rules that fired instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from preprocessing.text import delivery_scope, normalize

FIRM, COND, NONE = "Firm", "Conditional", "No Commitment"
_I = re.I


@dataclass(frozen=True)
class Rule:
    rule_id: str
    label: str
    description: str
    pattern: re.Pattern


def _r(rule_id, label, desc, pat):
    return Rule(rule_id, label, desc, re.compile(pat, _I))


NON_COMMIT = [
    _r("R1a", NONE, "States it cannot / is unable to confirm, commit, promise or say",
       r"\b(?:cannot|can not|unable to|not (?:be )?able to|not in a position to|have not been able to|regret that we cannot)\b"
       r"(?:\W+\w+){0,3}?\W+(?:confirm|commit|promise|give|say|tell|fix|provide|state|know)\b"),
    _r("R1b", NONE, "Delivery date is not yet decided / fixed / available",
       r"\b(?:yet to be (?:decided|finali[sz]ed|fixed|confirmed)|not (?:yet )?(?:been )?(?:fixed|decided|finali[sz]ed|available)|"
       r"no (?:delivery |dispatch )?(?:date|schedule|update|commitment|timeline)|too early)\b"),
    _r("R1c", NONE, "Promises only to share / revert / update later",
       r"\bwill (?:share|send|provide|inform|update|revert|advise|let you know|get back|keep you posted|contact|call)\b|"
       r"\bwill be discussed\b|\bwill follow\b(?!\W+(?:within|in|by|on)\b)"),
    _r("R1d", NONE, "Order still under review / being checked / waiting",
       r"\b(?:under review|is being reviewed|checking|reviewing|looking into|waiting for|in progress|do not expect|not expect)\b"),
    _r("R1e", NONE, "Negated delivery: 'will not deliver / won't get delivery / will not be delivered / not possible to deliver'",
       r"\b(?:will|shall|would) not (?:be able to )?(?:deliver|dispatch|ship|supply|send|reach|arrive|get|receive|be (?:delivered|dispatched|shipped|supplied|sent|ready))|"
       r"\b(?:delivery|dispatch|shipment|supply)\b(?:\W+\w+){0,6}?\W+(?:will not|is not|are not|would not) (?:be )?(?:possible|feasible|happen|done|made)\b|"
       r"\bnot (?:be )?possible to (?:deliver|dispatch|ship|supply)\b"),
]
CONDITIONS = [
    _r("R2a", COND, "Explicit condition word (subject to / depends on / provided / if / unless / once ...)",
       r"\b(?:subject to|depend(?:s|ing)? (?:up)?on|provided(?: that)?|if|unless|once|only after|only if|"
       r"as soon as|as long as|contingent (?:up)?on|conditional (?:up)?on|in case|in the event|permitting)\b"),
    _r("R2b", COND, "'after ...' used as a condition (not 'after dispatch / the PO date')",
       r"\bafter\b(?!\W+(?:dispatch|shipping|the po\b|po\b|the order|order|placement|placing))"),
]
HEDGES = [
    _r("R3a", COND, "Hedging verb: expect to / try to / hope / aim / plan to / intend",
       r"\b(?:expect(?:s|ed|ing)? to|will try|try(?:ing)? to|hope|aim(?:s|ing)?\b|plan(?:s|ning|ned)? to|planning|intend|do (?:our|my) best|endeavou?r)"),
    _r("R3b", COND, "Expectation without commitment: 'is expected', 'expected delivery'",
       r"\b(?:is|are) expected\b|\bexpected (?:delivery|dispatch|on|by|in)\b|\bestimate[sd]?\b|\bapproximately\b|\btentativ"),
    _r("R3c", COND, "Modal of possibility: may / might / could / should / likely / possible",
       r"\b(?:may|might|could|should|likely|possible|possibly)\b"),
    _r("R3d", COND, "Explicitly NOT guaranteed",
       r"\b(?:not guaranteed|cannot guarantee|can not guarantee|no guarantee|not guarantee)\b|\btarget\b"),
]
FIRM_RULES = [
    _r("R4a", FIRM, "Explicit confirmation / guarantee / assurance / commitment",
       r"\b(?:confirm(?:s|ed)?|guarantee[sd]?|assure[sd]?|commit(?:s|ted)? to|definitely|certainly|without fail|firm(?:ly)?)\b"),
    _r("R4b", FIRM, "Definite future: 'will (be) delivered / dispatched / reach / done'",
       r"\bwill (?:definitely |certainly )?(?:be )?(?:deliver|dispatch|ship|reach|arrive|supply|complete|made|done|at your|with you|take place)|\bshall\b"),
    _r("R4c", FIRM, "Already shipped / packed / scheduled",
       r"\b(?:has|have) been (?:dispatched|shipped|packed|loaded)|left our (?:factory|warehouse)|\bscheduled (?:for|to)\b|\bis loaded\b"),
]
TIME_HINT = re.compile(
    r"\b\d+\s*(?:-|to)?\s*\d*\s*(?:working |business )?(?:hours?|days?|weeks?|months?)\b|"
    r"\b(?:\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{1,2})\b|\bnext week\b|\btomorrow\b")
WILL = re.compile(r"\bwill\b", _I)

ALL_RULES = NON_COMMIT + CONDITIONS + HEDGES + FIRM_RULES + [
    Rule("R4d", FIRM, "'will' together with a stated time or date", re.compile("will")),
    Rule("R5", NONE, "Default: no commitment cue found", re.compile("$^")),
]
RULE_DESCRIPTIONS = {r.rule_id: f"{r.rule_id} [{r.label}] {r.description}" for r in ALL_RULES}

PRIORITY = {COND: 2, FIRM: 1, NONE: 0}


@dataclass
class RuleResult:
    label: str
    rules: list = field(default_factory=list)       # rule ids that fired for the winning sentence
    evidence: list = field(default_factory=list)    # (start, end) spans of delivery sentences
    explanation: str = ""


def _first(rules, text):
    return [r for r in rules if r.pattern.search(text)]


def classify_sentence(sentence: str):
    s = normalize(sentence)
    s_raw = sentence
    hit = _first(NON_COMMIT, s)
    if hit:
        return NONE, [h.rule_id for h in hit]
    hit = _first(CONDITIONS, s) + _first(HEDGES, s)
    if hit:
        return COND, [h.rule_id for h in hit]
    hit = _first(FIRM_RULES, s)
    if hit:
        return FIRM, [h.rule_id for h in hit]
    if WILL.search(s) and TIME_HINT.search(s_raw):
        return FIRM, ["R4d"]
    return NONE, ["R5"]


def classify(text: str) -> RuleResult:
    scope = delivery_scope(text)
    if not scope:
        return RuleResult(NONE, ["R5"], [], "No sentence about delivery was found.")
    best_label, best_rules, spans = NONE, ["R5"], []
    for start, end, sent in scope:
        spans.append((start, end))
        label, rules = classify_sentence(sent)
        if PRIORITY[label] > PRIORITY[best_label] or (best_rules == ["R5"] and label == NONE and rules != ["R5"]):
            best_label, best_rules = label, rules
    expl = "; ".join(RULE_DESCRIPTIONS[r] for r in best_rules if r in RULE_DESCRIPTIONS)
    return RuleResult(best_label, best_rules, spans, expl)


def predict(texts):
    """Uniform interface used by the registry: list of dicts."""
    out = []
    for t in texts:
        r = classify(t)
        out.append(dict(label=r.label, confidence=None, rules=r.rules, explanation=r.explanation))
    return out
