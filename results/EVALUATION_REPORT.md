# ProcureGuard AI - Evaluation Report (auto-generated)

Generated: 2026-12-04T08:19:14+00:00. All numbers below are computed from `results/predictions_*.csv`.

**Read first:** the main dataset is synthetic and template-generated; labels are assigned by construction and have not been independently annotated. The 'challenge' set (40 hand-written messages) is the better indicator of generalisation, but it was written by the same author as the rules, so it is not fully independent either. See README 'Limitations'.

## Data

| Split | Firm | Conditional | No Commitment | Total |
|---|---|---|---|---|
| train | 120 | 118 | 114 | 352 |
| val | 22 | 27 | 22 | 71 |
| test | 23 | 30 | 24 | 77 |
| challenge | 13 | 15 | 12 | 40 |

## Held-out test split (template groups never seen in training)

| Model | n | Accuracy | Macro-P | Macro-R | Macro-F1 | 95% CI macro-F1 | FP (not-firm called firm) | FN (firm missed) |
|---|---|---|---|---|---|---|---|---|
| Rule-Based NLP | 77 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000-1.000 | 0 | 0 |
| TF-IDF + Linear SVM | 77 | 0.948 | 0.948 | 0.956 | 0.949 | 0.896-0.988 | 3 | 0 |
| Transformer (DistilBERT) | 77 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000-1.000 | 0 | 0 |

**Rule-Based NLP - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 23 | 0 | 0 |
| Conditional | 0 | 30 | 0 |
| No Commitment | 0 | 0 | 24 |

**TF-IDF + Linear SVM - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 23 | 0 | 0 |
| Conditional | 3 | 26 | 1 |
| No Commitment | 0 | 0 | 24 |

**Transformer (DistilBERT) - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 23 | 0 | 0 |
| Conditional | 0 | 30 | 0 |
| No Commitment | 0 | 0 | 24 |

## Hand-written challenge set (never used for training or tuning)

| Model | n | Accuracy | Macro-P | Macro-R | Macro-F1 | 95% CI macro-F1 | FP (not-firm called firm) | FN (firm missed) |
|---|---|---|---|---|---|---|---|---|
| Rule-Based NLP | 40 | 0.900 | 0.903 | 0.897 | 0.899 | 0.791-0.977 | 0 | 1 |
| TF-IDF + Linear SVM | 40 | 0.825 | 0.845 | 0.832 | 0.834 | 0.705-0.928 | 5 | 2 |
| Transformer (DistilBERT) | 40 | 0.925 | 0.928 | 0.928 | 0.925 | 0.828-1.000 | 2 | 0 |

**Rule-Based NLP - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 12 | 0 | 1 |
| Conditional | 0 | 14 | 1 |
| No Commitment | 0 | 2 | 10 |

**TF-IDF + Linear SVM - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 11 | 2 | 0 |
| Conditional | 4 | 11 | 0 |
| No Commitment | 1 | 0 | 11 |

**Transformer (DistilBERT) - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 13 | 0 | 0 |
| Conditional | 1 | 13 | 1 |
| No Commitment | 1 | 0 | 11 |

## Validation split (used for model selection - optimistic)

| Model | n | Accuracy | Macro-P | Macro-R | Macro-F1 | 95% CI macro-F1 | FP (not-firm called firm) | FN (firm missed) |
|---|---|---|---|---|---|---|---|---|
| Rule-Based NLP | 71 | 1.000 | 1.000 | 1.000 | 1.000 | - | 0 | 0 |
| TF-IDF + Linear SVM | 71 | 0.972 | 0.972 | 0.975 | 0.973 | - | 0 | 0 |
| Transformer (DistilBERT) | 71 | 1.000 | 1.000 | 1.000 | 1.000 | - | 0 | 0 |

**Rule-Based NLP - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 22 | 0 | 0 |
| Conditional | 0 | 27 | 0 |
| No Commitment | 0 | 0 | 22 |

**TF-IDF + Linear SVM - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 22 | 0 | 0 |
| Conditional | 0 | 25 | 2 |
| No Commitment | 0 | 0 | 22 |

**Transformer (DistilBERT) - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 22 | 0 | 0 |
| Conditional | 0 | 27 | 0 |
| No Commitment | 0 | 0 | 22 |

## Information extraction (gold class used, so classification errors do not leak in)

| Field | val | test | challenge |
|---|---|---|---|
| timeline | 1.000 (n=71) | 1.000 (n=77) | 1.000 (n=40) |
| delivery_date | 1.000 (n=71) | 1.000 (n=77) | 0.975 (n=40) |
| condition_category | 1.000 (n=27) | 1.000 (n=30) | 0.733 (n=15) |
| supplier_from_signature | 1.000 (n=56) | 1.000 (n=59) | - |
| quantity | 1.000 (n=71) | 1.000 (n=77) | - |
| product | 0.958 (n=71) | 0.857 (n=77) | - |
| evidence_token_f1 | 0.819 (n=71) | 0.820 (n=77) | - |

_Extraction rules were tuned on train/val only; test/challenge are untouched._
