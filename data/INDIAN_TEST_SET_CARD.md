# Indian-English test set card

## What it is
`indian_test_set.csv` - 120 messages (40 Firm, 40 Conditional, 40 No Commitment) written one by one in Indian business English (no Hinglish): "kindly do the needful", LR numbers, e-way bills, transporter and truck-strike situations, monsoon and Diwali delays, port clearance at Nhava Sheva / JNPT / Mundra, dates like 18th January 2027, 22/01/2027, 14-Jan-2027. Message lengths and styles vary (one-line WhatsApp-like notes up to multi-sentence emails with price or quality remarks).

**It is NOT real supplier data.** It is author-written (by an AI assistant working with the team), so never describe it as "real" or "collected" data. What it adds over the main dataset is *independence from the templates*: no sentence frame is shared with training. A word-3-gram check shows the closest training message to any test message has Jaccard similarity 0.29 (median 0.06); the check is repeated in `tests/`.

## Order of events (so the numbers can be trusted)
1. The 120 messages were written and labelled using `LABELLING_GUIDE.md`.
2. The rule-based model was run on them **once, without changes**: accuracy 0.917 (macro-F1 0.917).
   - Later change (disclosed): one rule, R1e, was added so that negated delivery statements ("won't get delivery by ...") are No Commitment. It was triggered by a message a user typed into the live app, not by this set; no message here is affected and the score stayed 0.917. No other rule has been edited.
3. Only afterwards were ~1,040 extra Indian-context training messages generated (`build_dataset_v2.py`). Caveat: the same author wrote the test set and then the new training frames, so style overlap is possible even though sentences differ.
4. TF-IDF settings were chosen on the validation split only. The transformer (when trained) must also never see this file: `evaluation/train_transformer.py` trains on `split == "train"` only.

## Labels and the second annotator
Labels in `commitment_status` come from **one annotator** (the author). The column `second_annotator_label` is empty on purpose.

To get a defensible agreement figure:
1. Give two teammates `indian_test_set_for_annotators.csv` (messages only - it does **not** contain the author's labels). They read `LABELLING_GUIDE.md`, fill in the label column independently, and save the file.
2. Run `python -m evaluation.annotator_agreement annotator_A.csv annotator_B.csv`. It prints agreement and Cohen's kappa for each pair (author, A, B) and lists the disagreements.
3. Discuss disagreements against the guide, decide a final label, update `indian_test_set.csv`, and re-run `python -m evaluation.run_evaluation`. Report the kappa **and** that labels were adjudicated. Do not change model rules afterwards without saying so.

## Limits
- 120 messages: 95% bootstrap intervals are roughly +/-5 points wide.
- Synthetic wording; real emails have typos, long threads and attachments.
- A few messages are genuinely borderline (for example a bare date with a commitment word like "committed", or "tentatively" plus "not guaranteed"). Disagreement among human annotators on such cases is expected and informative.
- Hinglish and regional-language messages are deliberately out of scope.
