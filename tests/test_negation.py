"""Regression tests: negated delivery statements are NOT promises (reported by a user on the live app)."""
import pytest

from models import rule_based
from models.registry import predict


@pytest.mark.parametrize("msg", [
    "You won't get delivery by 26 December 2026",
    "You will not get delivery by 26 December 2026.",
    "We won't be able to deliver 200 pcs by 5 January 2027.",
    "We will not deliver before 5 January 2027.",
    "Delivery of the valves will not be possible within 7 days.",
    "Sorry, the order will not be delivered within two weeks.",
])
def test_negated_delivery_is_no_commitment_rule_based(msg):
    assert rule_based.classify(msg).label == "No Commitment"


@pytest.mark.parametrize("msg", [
    "We will not delay this order. Delivery will be made by 30 January 2027.",   # labelling guide edge case 3
    "Delivery will not be delayed; we will deliver in 5 days.",
    "We will deliver by 26 December 2026.",
])
def test_negation_of_something_else_stays_firm(msg):
    assert rule_based.classify(msg).label == "Firm"


def test_tfidf_handles_the_reported_message():
    assert predict("tfidf", ["You won't get delivery by 26 December 2026"])[0]["label"] == "No Commitment"
