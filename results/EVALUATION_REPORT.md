# ProcureGuard AI - Evaluation Report (auto-generated)

Generated: 2026-12-04T11:21:08+00:00. All numbers below are computed from `results/predictions_*.csv`.

**Read first:** the main dataset is synthetic and template-generated; labels are assigned by construction and have not been independently annotated. The 'challenge' (40) and 'indian' (120) sets were written message-by-message, never used for training or tuning, and are better indicators of generalisation - but they are author-written (not real supplier emails), the 'indian' set has a single annotator so far, and the author also wrote the rules. See README 'Limitations' and data/INDIAN_TEST_SET_CARD.md.

## Data

| Split | Firm | Conditional | No Commitment | Total |
|---|---|---|---|---|
| train | 362 | 360 | 392 | 1114 |
| val | 66 | 71 | 72 | 209 |
| test | 67 | 74 | 74 | 215 |
| challenge | 13 | 15 | 12 | 40 |
| indian | 40 | 40 | 40 | 120 |

## Held-out test split (template groups never seen in training)

| Model | n | Accuracy | Macro-P | Macro-R | Macro-F1 | 95% CI macro-F1 | FP (not-firm called firm) | FN (firm missed) |
|---|---|---|---|---|---|---|---|---|
| Rule-Based NLP | 215 | 0.977 | 0.979 | 0.975 | 0.976 | 0.954-0.995 | 0 | 5 |
| TF-IDF + Linear SVM | 215 | 0.935 | 0.944 | 0.932 | 0.934 | 0.897-0.964 | 1 | 11 |
| TF-IDF + Complement Naive Bayes | 215 | 0.926 | 0.929 | 0.924 | 0.925 | 0.887-0.958 | 5 | 8 |
| TF-IDF + Random Forest | 215 | 0.912 | 0.912 | 0.909 | 0.910 | 0.869-0.945 | 7 | 12 |
| TF-IDF + Gradient Boosting | 215 | 0.870 | 0.873 | 0.870 | 0.870 | 0.821-0.912 | 17 | 8 |
| TF-IDF + Neural Network (MLP) | 215 | 0.935 | 0.943 | 0.932 | 0.934 | 0.896-0.963 | 1 | 11 |
| Neural Network - BiLSTM (PyTorch) | 215 | 0.823 | 0.850 | 0.826 | 0.821 | 0.765-0.870 | 26 | 6 |
| Neural Network - TextCNN (PyTorch) | 215 | 0.800 | 0.829 | 0.802 | 0.804 | 0.750-0.854 | 33 | 10 |
| Transformer (DistilBERT) | 215 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000-1.000 | 0 | 0 |
| Transformer (XLM-RoBERTa, multilingual) | 215 | 0.991 | 0.991 | 0.991 | 0.991 | 0.976-1.000 | 1 | 0 |

**Rule-Based NLP - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 62 | 0 | 5 |
| Conditional | 0 | 74 | 0 |
| No Commitment | 0 | 0 | 74 |

**TF-IDF + Linear SVM - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 56 | 11 | 0 |
| Conditional | 0 | 74 | 0 |
| No Commitment | 1 | 2 | 71 |

**TF-IDF + Complement Naive Bayes - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 59 | 7 | 1 |
| Conditional | 0 | 74 | 0 |
| No Commitment | 5 | 3 | 66 |

**TF-IDF + Random Forest - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 55 | 11 | 1 |
| Conditional | 4 | 70 | 0 |
| No Commitment | 3 | 0 | 71 |

**TF-IDF + Gradient Boosting - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 59 | 8 | 0 |
| Conditional | 7 | 64 | 3 |
| No Commitment | 10 | 0 | 64 |

**TF-IDF + Neural Network (MLP) - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 56 | 10 | 1 |
| Conditional | 0 | 74 | 0 |
| No Commitment | 1 | 2 | 71 |

**Neural Network - BiLSTM (PyTorch) - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 61 | 6 | 0 |
| Conditional | 6 | 68 | 0 |
| No Commitment | 20 | 6 | 48 |

**Neural Network - TextCNN (PyTorch) - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 57 | 10 | 0 |
| Conditional | 16 | 58 | 0 |
| No Commitment | 17 | 0 | 57 |

**Transformer (DistilBERT) - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 67 | 0 | 0 |
| Conditional | 0 | 74 | 0 |
| No Commitment | 0 | 0 | 74 |

**Transformer (XLM-RoBERTa, multilingual) - confusion matrix (test; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 67 | 0 | 0 |
| Conditional | 0 | 74 | 0 |
| No Commitment | 1 | 1 | 72 |

## Independently written Indian-English test set (never used for training or tuning)

| Model | n | Accuracy | Macro-P | Macro-R | Macro-F1 | 95% CI macro-F1 | FP (not-firm called firm) | FN (firm missed) |
|---|---|---|---|---|---|---|---|---|
| Rule-Based NLP | 120 | 0.917 | 0.920 | 0.917 | 0.917 | 0.862-0.959 | 1 | 5 |
| TF-IDF + Linear SVM | 120 | 0.917 | 0.918 | 0.917 | 0.917 | 0.861-0.959 | 3 | 3 |
| TF-IDF + Complement Naive Bayes | 120 | 0.925 | 0.927 | 0.925 | 0.925 | 0.872-0.967 | 3 | 3 |
| TF-IDF + Random Forest | 120 | 0.900 | 0.906 | 0.900 | 0.899 | 0.840-0.950 | 4 | 5 |
| TF-IDF + Gradient Boosting | 120 | 0.833 | 0.844 | 0.833 | 0.832 | 0.762-0.894 | 10 | 4 |
| TF-IDF + Neural Network (MLP) | 120 | 0.917 | 0.918 | 0.917 | 0.917 | 0.861-0.959 | 3 | 3 |
| Neural Network - BiLSTM (PyTorch) | 120 | 0.833 | 0.860 | 0.833 | 0.832 | 0.761-0.897 | 15 | 1 |
| Neural Network - TextCNN (PyTorch) | 120 | 0.858 | 0.878 | 0.858 | 0.858 | 0.791-0.917 | 13 | 0 |
| Transformer (DistilBERT) | 120 | 0.958 | 0.959 | 0.958 | 0.958 | 0.917-0.991 | 1 | 1 |
| Transformer (XLM-RoBERTa, multilingual) | 120 | 0.967 | 0.969 | 0.967 | 0.966 | 0.928-0.992 | 1 | 0 |

**Rule-Based NLP - confusion matrix (indian; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 35 | 1 | 4 |
| Conditional | 0 | 38 | 2 |
| No Commitment | 1 | 2 | 37 |

**TF-IDF + Linear SVM - confusion matrix (indian; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 37 | 2 | 1 |
| Conditional | 2 | 37 | 1 |
| No Commitment | 1 | 3 | 36 |

**TF-IDF + Complement Naive Bayes - confusion matrix (indian; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 37 | 2 | 1 |
| Conditional | 2 | 38 | 0 |
| No Commitment | 1 | 3 | 36 |

**TF-IDF + Random Forest - confusion matrix (indian; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 35 | 1 | 4 |
| Conditional | 4 | 33 | 3 |
| No Commitment | 0 | 0 | 40 |

**TF-IDF + Gradient Boosting - confusion matrix (indian; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 36 | 1 | 3 |
| Conditional | 6 | 29 | 5 |
| No Commitment | 4 | 1 | 35 |

**TF-IDF + Neural Network (MLP) - confusion matrix (indian; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 37 | 2 | 1 |
| Conditional | 2 | 37 | 1 |
| No Commitment | 1 | 3 | 36 |

**Neural Network - BiLSTM (PyTorch) - confusion matrix (indian; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 39 | 1 | 0 |
| Conditional | 5 | 34 | 1 |
| No Commitment | 10 | 3 | 27 |

**Neural Network - TextCNN (PyTorch) - confusion matrix (indian; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 40 | 0 | 0 |
| Conditional | 5 | 33 | 2 |
| No Commitment | 8 | 2 | 30 |

**Transformer (DistilBERT) - confusion matrix (indian; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 39 | 0 | 1 |
| Conditional | 1 | 39 | 0 |
| No Commitment | 0 | 3 | 37 |

**Transformer (XLM-RoBERTa, multilingual) - confusion matrix (indian; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 40 | 0 | 0 |
| Conditional | 0 | 40 | 0 |
| No Commitment | 1 | 3 | 36 |

## Hand-written challenge set (never used for training or tuning)

| Model | n | Accuracy | Macro-P | Macro-R | Macro-F1 | 95% CI macro-F1 | FP (not-firm called firm) | FN (firm missed) |
|---|---|---|---|---|---|---|---|---|
| Rule-Based NLP | 40 | 0.900 | 0.903 | 0.897 | 0.899 | 0.791-0.977 | 0 | 1 |
| TF-IDF + Linear SVM | 40 | 0.975 | 0.976 | 0.978 | 0.976 | 0.915-1.000 | 1 | 0 |
| TF-IDF + Complement Naive Bayes | 40 | 0.925 | 0.924 | 0.924 | 0.924 | 0.821-1.000 | 1 | 1 |
| TF-IDF + Random Forest | 40 | 0.750 | 0.768 | 0.764 | 0.747 | 0.597-0.873 | 2 | 4 |
| TF-IDF + Gradient Boosting | 40 | 0.800 | 0.828 | 0.815 | 0.798 | 0.663-0.920 | 4 | 2 |
| TF-IDF + Neural Network (MLP) | 40 | 0.975 | 0.976 | 0.972 | 0.973 | 0.904-1.000 | 1 | 0 |
| Neural Network - BiLSTM (PyTorch) | 40 | 0.850 | 0.861 | 0.852 | 0.850 | 0.718-0.949 | 4 | 1 |
| Neural Network - TextCNN (PyTorch) | 40 | 0.875 | 0.891 | 0.885 | 0.878 | 0.760-0.968 | 4 | 1 |
| Transformer (DistilBERT) | 40 | 0.925 | 0.925 | 0.928 | 0.925 | 0.830-1.000 | 1 | 0 |
| Transformer (XLM-RoBERTa, multilingual) | 40 | 0.975 | 0.976 | 0.978 | 0.976 | 0.916-1.000 | 1 | 0 |

**Rule-Based NLP - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 12 | 0 | 1 |
| Conditional | 0 | 14 | 1 |
| No Commitment | 0 | 2 | 10 |

**TF-IDF + Linear SVM - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 13 | 0 | 0 |
| Conditional | 1 | 14 | 0 |
| No Commitment | 0 | 0 | 12 |

**TF-IDF + Complement Naive Bayes - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 12 | 1 | 0 |
| Conditional | 0 | 14 | 1 |
| No Commitment | 1 | 0 | 11 |

**TF-IDF + Random Forest - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 9 | 2 | 2 |
| Conditional | 2 | 9 | 4 |
| No Commitment | 0 | 0 | 12 |

**TF-IDF + Gradient Boosting - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 11 | 0 | 2 |
| Conditional | 4 | 9 | 2 |
| No Commitment | 0 | 0 | 12 |

**TF-IDF + Neural Network (MLP) - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 13 | 0 | 0 |
| Conditional | 0 | 15 | 0 |
| No Commitment | 1 | 0 | 11 |

**Neural Network - BiLSTM (PyTorch) - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 12 | 0 | 1 |
| Conditional | 2 | 12 | 1 |
| No Commitment | 2 | 0 | 10 |

**Neural Network - TextCNN (PyTorch) - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 12 | 0 | 1 |
| Conditional | 4 | 11 | 0 |
| No Commitment | 0 | 0 | 12 |

**Transformer (DistilBERT) - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 13 | 0 | 0 |
| Conditional | 1 | 13 | 1 |
| No Commitment | 0 | 1 | 11 |

**Transformer (XLM-RoBERTa, multilingual) - confusion matrix (challenge; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 13 | 0 | 0 |
| Conditional | 1 | 14 | 0 |
| No Commitment | 0 | 0 | 12 |

## Validation split (used for model selection - optimistic)

| Model | n | Accuracy | Macro-P | Macro-R | Macro-F1 | 95% CI macro-F1 | FP (not-firm called firm) | FN (firm missed) |
|---|---|---|---|---|---|---|---|---|
| Rule-Based NLP | 209 | 1.000 | 1.000 | 1.000 | 1.000 | - | 0 | 0 |
| TF-IDF + Linear SVM | 209 | 1.000 | 1.000 | 1.000 | 1.000 | - | 0 | 0 |
| TF-IDF + Complement Naive Bayes | 209 | 0.943 | 0.944 | 0.942 | 0.942 | - | 4 | 5 |
| TF-IDF + Random Forest | 209 | 0.990 | 0.991 | 0.990 | 0.990 | - | 0 | 2 |
| TF-IDF + Gradient Boosting | 209 | 0.947 | 0.950 | 0.949 | 0.947 | - | 10 | 1 |
| TF-IDF + Neural Network (MLP) | 209 | 0.976 | 0.977 | 0.976 | 0.976 | - | 0 | 3 |
| Neural Network - BiLSTM (PyTorch) | 209 | 0.947 | 0.955 | 0.949 | 0.948 | - | 0 | 0 |
| Neural Network - TextCNN (PyTorch) | 209 | 0.981 | 0.981 | 0.980 | 0.981 | - | 1 | 3 |
| Transformer (DistilBERT) | 209 | 1.000 | 1.000 | 1.000 | 1.000 | - | 0 | 0 |
| Transformer (XLM-RoBERTa, multilingual) | 209 | 1.000 | 1.000 | 1.000 | 1.000 | - | 0 | 0 |

**Rule-Based NLP - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 66 | 0 | 0 |
| Conditional | 0 | 71 | 0 |
| No Commitment | 0 | 0 | 72 |

**TF-IDF + Linear SVM - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 66 | 0 | 0 |
| Conditional | 0 | 71 | 0 |
| No Commitment | 0 | 0 | 72 |

**TF-IDF + Complement Naive Bayes - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 61 | 3 | 2 |
| Conditional | 0 | 71 | 0 |
| No Commitment | 4 | 3 | 65 |

**TF-IDF + Random Forest - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 64 | 2 | 0 |
| Conditional | 0 | 71 | 0 |
| No Commitment | 0 | 0 | 72 |

**TF-IDF + Gradient Boosting - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 65 | 0 | 1 |
| Conditional | 0 | 71 | 0 |
| No Commitment | 10 | 0 | 62 |

**TF-IDF + Neural Network (MLP) - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 63 | 0 | 3 |
| Conditional | 0 | 71 | 0 |
| No Commitment | 0 | 2 | 70 |

**Neural Network - BiLSTM (PyTorch) - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 66 | 0 | 0 |
| Conditional | 0 | 71 | 0 |
| No Commitment | 0 | 11 | 61 |

**Neural Network - TextCNN (PyTorch) - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 63 | 3 | 0 |
| Conditional | 0 | 71 | 0 |
| No Commitment | 1 | 0 | 71 |

**Transformer (DistilBERT) - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 66 | 0 | 0 |
| Conditional | 0 | 71 | 0 |
| No Commitment | 0 | 0 | 72 |

**Transformer (XLM-RoBERTa, multilingual) - confusion matrix (val; rows = true, columns = predicted)**

| true \ pred | Firm | Conditional | No Commitment |
|---|---|---|---|
| Firm | 66 | 0 | 0 |
| Conditional | 0 | 71 | 0 |
| No Commitment | 0 | 0 | 72 |

## Information extraction (gold class used, so classification errors do not leak in)

| Field | val | test | challenge | indian |
|---|---|---|---|---|
| timeline | 1.000 (n=209) | 0.981 (n=215) | 1.000 (n=40) | 0.975 (n=120) |
| delivery_date | 0.885 (n=209) | 0.935 (n=215) | 0.975 (n=40) | 0.958 (n=120) |
| condition_category | 0.930 (n=71) | 0.878 (n=74) | 0.733 (n=15) | 0.625 (n=40) |
| supplier_from_signature | 0.851 (n=168) | 0.882 (n=170) | - | - |
| quantity | 0.919 (n=209) | 0.912 (n=215) | - | - |
| product | 0.890 (n=209) | 0.809 (n=215) | - | - |
| evidence_token_f1 | 0.756 (n=209) | 0.724 (n=215) | - | - |

_Extraction rules were tuned on train/val of the original 500 messages only; test, challenge and indian sets are untouched._
