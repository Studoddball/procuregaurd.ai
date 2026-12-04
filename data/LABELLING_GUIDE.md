# Labelling guide - delivery commitment

Each message is labelled by what the supplier says about **delivery**. Judge the message as a buyer would: *can I plan production around this?*

| Label | Definition | Typical cues |
|---|---|---|
| **Firm** | A delivery/dispatch promise with no hedge or condition attached. | "we confirm", "we guarantee", "will be delivered within 5 days", "on 12 December without fail" |
| **Conditional** | A delivery offer that is hedged, estimated or depends on something. | "expect to", "try to", "hope", "likely", "subject to", "depending on", "if / once / provided / unless", "only after", "not guaranteed" |
| **No Commitment** | No delivery promise: refusal, postponement, "we'll update you", information requests, general lead-time information. | "cannot confirm", "will revert", "yet to be decided", "checking", "standard lead time is …" |

## Edge-case decisions

1. **Condition already satisfied → Firm.** "Payment has been received, so we will dispatch within 3 days." "Stock is available, and we confirm dispatch…"
2. **Condition word used for something else → Firm.** "No conditions attached." "We have no pending issues; …will be delivered…"
3. **Negation changes the label.**
   - "We cannot *confirm* the date" → No Commitment.
   - "We cannot *guarantee* delivery within 7 days unless X" → Conditional (a time is offered, with a condition).
   - "We *will not delay* this order: … will be delivered within 5 days" → Firm.
4. **A promise to share information later is not a delivery promise.** "We will share the delivery schedule soon" → No Commitment, even if it names a time ("will revert within two days").
5. **General lead time is information, not a commitment.** "Our standard lead time is 8-10 weeks" → No Commitment.
6. **A conditional promise without a time is still Conditional.** "We will deliver as soon as stock is available."
7. **Fixed date = Firm** (even if it is a *revised* date), unless hedged.
8. **Other topics are ignored for the label.** Price changes and quality complaints do not change the class; they are recorded in `price_change_flag` / `quality_issue_flag`.

## Other fields

| Field | Rule |
|---|---|
| `delivery_timeline` | Duration promised or offered (`7 days`, `2 weeks`, `10-12 days`, `5 working days`). "Not specified" for No Commitment. |
| `delivery_date` | Calendar date as written (`12 December 2026`). "Not specified" if none. |
| `condition` | One category: Stock availability, Advance payment, Customs clearance, Transport availability, Customer approval, Raw material supply, Production capacity, Weather, Quality inspection. "None" if not conditional. |
| `quantity`, `product` | As written in the message; "Not specified" if absent. |
| `evidence` | The sentence(s) that justify the label. |

## Inter-annotator check (to do before final submission)

`data/indian_test_set_for_annotators.csv` holds the 120 independently written messages with no labels (see `INDIAN_TEST_SET_CARD.md` and `python -m evaluation.annotator_agreement`). `data/review_sample.csv` holds 60 random template messages. Two team members should label them independently **without** looking at the `label_by_construction` column, then compute Cohen's kappa and resolve disagreements. The current labels come from the generator, not from human annotation.
