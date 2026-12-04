# ProcureGuard AI
**Supplier Risk Detection & Procurement Intelligence** - turning supplier communications into actionable procurement intelligence.

An academic NLP project (MBA AI & Business Analytics, IIM Jammu). It detects whether a supplier message contains a **Firm**, **Conditional / Tentative** or **No** delivery commitment, extracts the key details, and compares three NLP approaches on the same data:

| # | Approach | Where |
|---|---|---|
| 1 | Rule-based NLP (IF-THEN rules, negation and condition aware) | `models/rule_based.py` |
| 2 | TF-IDF + Logistic Regression / Linear SVM | `models/tfidf_ml.py` |
| 3 | Pretrained transformer (DistilBERT, fine-tuned) | `models/transformer.py`, `evaluation/train_transformer.py` |

> **All data are synthetic.** Nothing here is real company data. Recommendations are decision support - the procurement decision stays with the user.

## Status - read this first

| Part | Status |
|---|---|
| Dataset (500 + 40 challenge), preprocessing, extraction | Built and tested |
| Rule-based and TF-IDF models, evaluation, metrics | Built, **run, and evaluated** (numbers below are real outputs) |
| Streamlit app (6 pages) | Written; each page was executed end-to-end against the real data with a *fake* Streamlit in tests. **It has not been opened in a real browser yet** - please run it and report any visual or API issue |
| Transformer | Code and Colab notebook written. **Not trained or evaluated** (PyTorch could not be installed where this was built). The app shows "not run" instead of numbers until you train it |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The repository already contains the dataset, the saved predictions and `results/metrics.json`, so the app works immediately with the rule-based and TF-IDF models.

### Reproduce every result from scratch
```bash
python data/build_dataset.py            # regenerate the synthetic dataset (seeded)
python -m evaluation.run_baselines      # rule-based predictions + TF-IDF model selection on validation
# optional: transformer (GPU recommended) - see "Transformer" below
python -m evaluation.run_evaluation     # metrics.json + EVALUATION_REPORT.md from saved predictions
python -m pytest -q tests               # 62 tests
```

### Transformer (needs PyTorch)
1. Easiest: open `notebooks/train_transformer_colab.ipynb` in Google Colab (free T4 GPU, ~3 min), upload the project zip, run the cells, download `transformer_artifacts.zip` and unzip it into this project.
2. Or locally: `pip install torch transformers`, then `python -m evaluation.train_transformer --smoke` (checks setup), then `python -m evaluation.train_transformer` (CPU: roughly 10-20 min), then `python -m evaluation.run_evaluation`.

Download size is about 270 MB (`distilbert-base-uncased`). Until it is trained the app says so; it never shows placeholder predictions.

## Results snapshot (real output of `evaluation.run_evaluation`)

| Model | Test split (n=77) acc / macro-F1 | FP / FN* | Challenge set (n=40) acc / macro-F1 | FP / FN* |
|---|---|---|---|---|
| Rule-based | 1.000 / 1.000 | 0 / 0 | 0.900 / 0.899 | 0 / 1 |
| TF-IDF + Linear SVM | 0.948 / 0.949 | 3 / 0 | 0.825 / 0.834 | 5 / 2 |
| Transformer | not run | | not run | |

\*FP = a non-firm message called Firm (the costly error); FN = a firm promise missed. Full tables, confusion matrices, confidence intervals and error samples: `results/EVALUATION_REPORT.md` and the *Model Performance* page.

### How to interpret this honestly
- **The 100% rule-based test score is not evidence that rules beat machine learning.** The same author wrote the rules and the sentence templates, so the rules "know" the test style. On the hand-written challenge set the rules fall to 90%, and they would likely fall further on real emails.
- The TF-IDF model never sees whole template patterns from the test split, so its 94.8% is a fairer picture of learning from examples - but it is still template-style text.
- With 77 and 40 messages, differences of a few points are noise (the bootstrap intervals in the report show this, and they are optimistic because messages from one template are correlated).
- **Business reading:** every error type matters differently. A **false positive** (a hedge read as a promise) lets a buyer plan production around a delivery the supplier never promised; a **false negative** only costs a follow-up email. TF-IDF's mistakes on the challenge set are mostly of the costly kind - hedges phrased in ways it never saw ("weather permitting", "we intend to… will depend on…") were read as firm. The rules miss wording they do not know ("no changes expected", "though no guarantee is given") and over-trigger on words like "once" in a sentence that promises nothing.
- Next steps for a stronger study: have teammates write a fresh test set; double-annotate `data/review_sample.csv`; add real (anonymised) messages; then train and report the transformer.

## What the app shows

| Page | Content |
|---|---|
| Overview | KPI cards, distribution donut, monthly stacked bars, recent messages |
| Message Analysis | Paste text or upload CSV (`message` column); choose a model or compare all; class, confidence, timeline, date, quantity, product, conditions, highlighted evidence, risk indicator, suggested action; CSV download |
| Commitment Classification | Filterable/searchable table of all messages with detail view |
| Risk Analytics | Category distribution, supplier summary (counts only, **no ranking or score**), reasons for conditional commitments, timeline distribution, monthly trend |
| Model Performance | Reads `results/metrics.json` only: metrics, CIs, confusion matrices, FP/FN analysis, error samples, extraction accuracy |
| Recommendations | Class → action mapping, follow-up list, disclaimer |

Sidebar: choose the model for the dashboards and whether to include only the held-out test split.

**Confidence:** logistic regression and the transformer give probabilities. The linear SVM gives none (the app shows its decision margin instead). Rule-based output shows the rules that fired.

## NLP concepts demonstrated
Text normalisation and negation-safe stop-word handling · sentence segmentation and scoping · rule-based pattern matching · regular-expression information extraction · TF-IDF with n-grams · linear classifiers · hyper-parameter selection on a validation split · transfer learning with a pretrained transformer · precision / recall / macro-F1 / confusion matrix · bootstrap uncertainty · error analysis.
NLTK and spaCy are **not** required: tokenisation and stop-words are implemented in `preprocessing/text.py`.

## Project structure
```
app.py                       entry point, navigation, global filters
pages/                       six Streamlit pages
models/                      rule_based.py, tfidf_ml.py, transformer.py, registry.py, saved/
preprocessing/text.py        normalisation, tokenisation, sentence scoping
extraction/extractor.py      timeline, date, quantity, product, conditions, supplier, evidence
evaluation/                  run_baselines, train_transformer, run_evaluation, metrics
utils/                       config, data access, analysis glue, UI helpers
data/                        dataset, challenge set, generator, DATASET_CARD, LABELLING_GUIDE
results/                     predictions_*.csv, metrics.json, EVALUATION_REPORT.md, tfidf_grid.csv
notebooks/                   Colab notebook for the transformer
tests/                       62 tests incl. fake-Streamlit page runs
```

## Method notes
- **No leakage:** whole sentence-pattern groups are assigned to one split; the TF-IDF grid is scored on validation only; test/challenge are scored once at the end. Rules and extraction patterns were developed from train/val only.
- **Same data for every model:** all three write `results/predictions_<model>.csv` with identical rows and labels; metrics are computed by one script.
- **TF-IDF is retrained on load** from the train split (about one second) using the saved best configuration, so there is no pickle compatibility problem.
- **Extraction** only searches delivery sentences, so "we will revert within two days" is not mistaken for a delivery time. Missing values are shown as *Not specified*; timeline, date and conditions are hidden when the predicted class is *No Commitment*.

## Limitations
Synthetic template-style data · labels by construction, not human-annotated · single author for rules, templates and challenge set · English only · short messages · small test sets · rule-based extraction (product detection is approximate; the 'Other condition' bucket catches unseen wording) · the supplier and date columns are generated · no supplier ranking or risk score is produced because there is no documented methodology or enough data for one.

## Privacy and responsible use
No personal data. For real emails, anonymise names, addresses, phone numbers and reference numbers first and obtain permission. Model outputs can be wrong; always review before acting.

## Acknowledgements
- Code, dataset generator, rules and documentation were drafted with AI assistance (Claude, Anthropic) and reviewed by the team - please state this in the report.
- Libraries: pandas, NumPy, scikit-learn, Streamlit, Plotly; PyTorch and Hugging Face Transformers for the optional transformer.
- Pretrained model: `distilbert-base-uncased` (Sanh et al., 2019, "DistilBERT, a distilled version of BERT"), loaded from the Hugging Face Hub; fine-tuned here on our synthetic data.
- No external LLM API is used for any of the three approaches.
