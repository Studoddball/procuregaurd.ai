# Dataset card - ProcureGuard AI supplier messages

## Summary
| | |
|---|---|
| Files | `supplier_messages.csv` (1,538 rows; v2), `supplier_messages_v1.csv` (the original 500), `challenge_set.csv` (40), `indian_test_set.csv` (120, see `INDIAN_TEST_SET_CARD.md`), `review_sample.csv` (60 for manual review) |
| Origin | **Fully synthetic.** `build_dataset.py` (seed 20261201) makes the original 500; `build_dataset_v2.py` (seed 20261204) adds ~1,040 Indian-context template messages (including 8 negated-delivery frames such as "we will not be able to deliver ...") (Indian suppliers, products, units, date formats, e-way bill / transporter / monsoon context; no Hinglish). No real company, supplier or person. Supplier names are invented. |
| Task | 3-class classification: Firm / Conditional / No Commitment |
| Language | English |
| Class balance | Firm 495 · Conditional 505 · No Commitment 538 |

**This is not real company data and must never be described as such.**

## How the main dataset was made
1. About 30 hand-written *frames* per class (sentence patterns with slots for product, quantity, duration, date and condition).
2. Slots are filled from lists (v1: 20 products, 19 duration phrasings, 12 dates; v2: 20 more Indian-context products, 16 duration phrasings, 14 date formats; 9 condition categories with 2-3 phrasings each in both).
3. Each core sentence is wrapped in a greeting, optional neutral / price-change / quality-complaint sentence, and a signature, so the models see realistic noise (PO numbers, percentages, unrelated dates).
4. Some frames are deliberately tricky: negation ("cannot confirm" vs "cannot guarantee"), condition words in firm messages ("stock is available, we confirm…"), durations that refer to *updates* ("will revert within two days").
5. The **label is decided by the frame** (label by construction). The frame's `template_group` id is stored.

## Splits (no leakage)
Whole frames (`template_group`) are assigned to one split, so a test message never shares a sentence pattern with a training message. Duplicates are removed (checked in `tests/`).

| Split | Rows |
|---|---|
| train | 1,114 |
| val | 209 |
| test | 215 |
| challenge | 40 (separate file) |
| indian | 120 (separate file, never trained on) |

v1's 500 messages keep their original splits; v2 frames are split the same way (about 70 / 15 / 15 of frames per class). 187 template groups in total.

## Challenge set
40 messages written by hand in different wording and structure (multi-sentence emails, informal phrasing, cues the frames do not contain such as "pending", "assuming", "weather permitting"). Never used for training or for tuning rules or settings.

## Columns
`message_id, supplier_name, received_date, message, delivery_timeline, delivery_date, quantity, product, commitment_status, condition, evidence, recommended_action, price_change_flag, quality_issue_flag, template_group, split, annotation_source`

`received_date` is **randomly generated** between June and November 2026 - monthly trends in the app show the method, not a real trend.

## Known limitations
- **Template style.** Real supplier emails are messier (typos, long threads, attachments, other languages). Scores here will be higher than on real data.
- **Labels are not human-annotated.** Edge-case decisions are in `LABELLING_GUIDE.md`; the team should review `review_sample.csv`.
- **Author overlap.** The same author wrote the frames, the rules and the challenge set, so rule-based scores are optimistic even on the challenge set. A fresh set written by teammates would be a stronger test.
- **Small test sets** (215, 120 and 40 messages) → wide uncertainty; messages from one template are correlated, so intervals are optimistic.
- **More templates are not more realism.** v2 adds variety in wording and Indian context, but every training message still comes from a hand-written frame. The independent check is `indian_test_set.csv`.
- Only delivery commitment is modelled. Price/quality flags are metadata only.

## Privacy
No personal or confidential data. If real emails are added later: anonymise names, e-mail addresses, phone numbers, PO and invoice numbers first, and get permission.
