# ProcureGuard AI
**Supplier Risk Detection & Procurement Intelligence** - turning supplier communications into actionable procurement intelligence.

An academic NLP project (MBA AI & Business Analytics, IIM Jammu). It detects whether a supplier message contains a **Firm**, **Conditional / Tentative** or **No** delivery commitment, extracts the key details, and compares NLP approaches on the same data - three core ones (rule-based, TF-IDF + linear model, pretrained transformer) plus extra classical and neural models:

| # | Approach | Where |
|---|---|---|
| 1 | Rule-based NLP (IF-THEN rules, negation and condition aware) | `models/rule_based.py` |
| 2 | TF-IDF + Logistic Regression / Linear SVM | `models/tfidf_ml.py` |
| 3 | Pretrained transformer (DistilBERT, fine-tuned) | `models/transformer.py`, `evaluation/train_transformer.py` |
| 4 | TF-IDF + Naive Bayes / Random Forest / Gradient Boosting | `models/sk_models.py`, `evaluation/run_extra_models.py` |
| 5 | TF-IDF + feed-forward neural network (MLP) | `models/sk_models.py` |
| 6 | BiLSTM and TextCNN trained from scratch in PyTorch | `models/neural_torch.py`, `evaluation/train_neural.py` |
| 7 | Multilingual transformer (XLM-RoBERTa) | `evaluation/train_transformer.py --model xlm-roberta-base --key xlmr` |

> **All data are synthetic.** Nothing here is real company data. Recommendations are decision support - the procurement decision stays with the user.

## Status - read this first

| Part | Status |
|---|---|
| Dataset v2 (1,538 template messages) + 40 challenge + **120 independently written Indian-English test messages**, preprocessing, extraction | Built and tested |
| Rule-based, TF-IDF + linear model, Naive Bayes, Random Forest, Gradient Boosting, MLP, evaluation, metrics | Built, **run, and evaluated** (numbers below are real outputs) |
| BiLSTM, TextCNN (PyTorch), XLM-RoBERTa | Code written, **not run yet** - PyTorch is not installable where this was built. Train them with `notebooks/train_neural_models_colab.ipynb`; the app shows "not run" until you do |
| Streamlit app (6 pages) | Written; each page was executed end-to-end against the real data with a *fake* Streamlit in tests. **It has not been opened in a real browser yet** - please run it and report any visual or API issue |
| Transformer | A first run on the original 500 messages worked (5 epochs on a T4) but is **superseded**: the data changed, so it must be **retrained** on v2 (same Colab notebook). The app shows "not run" until then |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The repository already contains the dataset, the saved predictions and `results/metrics.json`, so the app works immediately with the rule-based and TF-IDF models.

### Reproduce every result from scratch
```bash
python data/build_dataset.py            # the original 500 synthetic messages (seeded)
python data/build_dataset_v2.py         # + ~1,040 Indian-context messages -> supplier_messages.csv (1,538)
python data/build_indian_test_set.py    # the 120 independently written test messages (+ blind annotator sheet)
python -m evaluation.run_baselines      # rule-based predictions + TF-IDF model selection on validation
python -m evaluation.run_extra_models   # Naive Bayes, Random Forest, Gradient Boosting, MLP (grids scored on validation)
# optional: BiLSTM / TextCNN / DistilBERT / XLM-R (GPU recommended) - see "PyTorch models" below
python -m evaluation.run_evaluation     # metrics.json + EVALUATION_REPORT.md from saved predictions
python -m pytest -q tests               # 89 tests
```

### PyTorch models: BiLSTM, TextCNN, DistilBERT, XLM-RoBERTa (need PyTorch)
1. Easiest: open `notebooks/train_neural_models_colab.ipynb` in Google Colab (free T4 GPU, ~15 min in total), upload the project zip, run the cells, download `neural_results.zip` and unzip it into this project.
2. Or locally: `pip install torch transformers`, then for each model run its `--smoke` test first: `python -m evaluation.train_neural --arch lstm --smoke` (also `cnn`), `python -m evaluation.train_transformer --smoke`; then the full runs (`--arch lstm`, `--arch cnn`, `train_transformer`, and `train_transformer --model xlm-roberta-base --key xlmr --lr 2e-5 --epochs 6 --warmup 0.1`); then `python -m evaluation.run_evaluation`.

Download size is about 270 MB (`distilbert-base-uncased`). Until it is trained the app says so; it never shows placeholder predictions.

## Results snapshot (real output of `evaluation.run_evaluation`)

| Model | Test split (n=215) acc / macro-F1 | **Indian-English set (n=120)** acc / macro-F1 | FP / FN* (Indian set) | Challenge set (n=40) acc / macro-F1 |
|---|---|---|---|---|
| Rule-Based NLP | 0.977 / 0.976 | 0.917 / 0.917 | 1 / 5 | 0.900 / 0.899 |
| TF-IDF + Linear SVM | 0.935 / 0.934 | 0.917 / 0.917 | 3 / 3 | 0.975 / 0.976 |
| TF-IDF + Complement Naive Bayes | 0.926 / 0.925 | 0.925 / 0.925 | 3 / 3 | 0.925 / 0.924 |
| TF-IDF + Random Forest | 0.912 / 0.910 | 0.900 / 0.899 | 4 / 5 | 0.750 / 0.747 |
| TF-IDF + Gradient Boosting | 0.870 / 0.870 | 0.833 / 0.832 | 10 / 4 | 0.800 / 0.798 |
| TF-IDF + Neural Network (MLP) | 0.935 / 0.934 | 0.917 / 0.917 | 3 / 3 | 0.975 / 0.973 |
| BiLSTM, TextCNN, DistilBERT, XLM-RoBERTa | not run yet (train in Colab) | | | |

\*FP = a non-firm message called Firm (the costly error); FN = a firm promise missed. Full tables, confusion matrices, confidence intervals and error samples: `results/EVALUATION_REPORT.md` and the *Model Performance* page.

### How to interpret this honestly
- **Use the Indian-English column, not the test-split column, as the headline.** The test split uses new sentence *templates*, but the same author wrote the rules and the templates. The 120 Indian-English messages were written one by one, never used for training, and the rules were run on them once and not changed afterwards. Both classical models score 91.7% there (95% intervals of roughly +/-5 points), so **neither is better**.
- **Labels on that set come from one annotator.** Two teammates still need to label it blind so we can report agreement (Cohen's kappa) - see `data/INDIAN_TEST_SET_CARD.md`.
- **The set is author-written, not real supplier email.** Real messages will be messier and scores would probably be lower.
- **Business reading:** a **false positive** (a hedge read as a promise) lets a buyer plan production around a delivery the supplier never promised; a **false negative** only costs a follow-up email. TF-IDF's costly errors on the Indian set include a hedge phrased with "Tentatively ... not guaranteed" and one with "unless there is a delay in customs" being read as firm, and a price-increase message read as firm. The rules miss firm statements without a commitment word ("delivery ... is fixed for 18th January", "committed for 25 January") and misread "Delivery cannot be confirmed" because of the word "confirmed".
- **Change log - negation fix (after the Indian set was first evaluated).** A user typed "You won't get delivery by 26 December 2026" into the live app and it came out Firm (rules saw "will" + a date and ignored the "not"). Fixed by adding rule R1e (negated delivery -> No Commitment) and by adding 8 negated-delivery templates (~48 messages) to the training data. The Indian set contains no such message, so its scores did not move (rule-based 0.917 before and after), but the fact that a rule was edited after seeing that set is stated here on purpose. Regression tests: `tests/test_negation.py`.
- **Extraction on the Indian set:** timeline 97.5%, delivery date 95.8%, condition category only 62.5% (n=40) - the condition-category rules are the weakest part and are a good place to improve (report it as such).
- **The extra classical models do not beat the simple one.** On the Indian-English set the MLP ties the linear SVM (0.917) and Complement Naive Bayes is 0.925, all within noise of each other; Random Forest (0.899) and especially Gradient Boosting (0.832, with 10 false positives) are worse. With ~1,100 short, template-like training messages, a bigger model family is not an advantage. Do not read the 0.925-vs-0.917 gap as a ranking.
- Next steps for a stronger study: two teammates label the Indian set; retrain the transformer on v2 (Colab) and report it; add real (anonymised, permitted) messages.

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
models/                      rule_based.py, tfidf_ml.py, sk_models.py, neural_torch.py, transformer.py, registry.py, saved/
preprocessing/text.py        normalisation, tokenisation, sentence scoping
extraction/extractor.py      timeline, date, quantity, product, conditions, supplier, evidence
evaluation/                  run_baselines, run_extra_models, train_neural, train_transformer, run_evaluation, annotator_agreement, metrics
utils/                       config, data access, analysis glue, UI helpers
data/                        dataset, challenge set, generator, DATASET_CARD, LABELLING_GUIDE
results/                     predictions_*.csv, metrics.json, EVALUATION_REPORT.md, tfidf_grid.csv, grid_*.csv
notebooks/                   Colab notebook for the PyTorch models
tests/                       89 tests incl. fake-Streamlit page runs
```

## Method notes
- **No leakage:** whole sentence-pattern groups are assigned to one split; the TF-IDF grid is scored on validation only; test/challenge are scored once at the end. Rules and extraction patterns were developed from train/val only.
- **Same data and same tuning rule for every model:** every model writes `results/predictions_<model>.csv` with identical rows and labels; metrics are computed by one script.
- **The scikit-learn models are retrained on load** from the train split (a few seconds) using the saved best configuration, so there is no pickle compatibility problem. Each has a small grid scored on validation macro-F1 only; one fixed seed (42), no averaging over seeds.
- **Extraction** only searches delivery sentences, so "we will revert within two days" is not mistaken for a delivery time. Missing values are shown as *Not specified*; timeline, date and conditions are hidden when the predicted class is *No Commitment*.

## Limitations
Synthetic template-style data · labels by construction, not human-annotated · single author for rules, templates and challenge set · English only · short messages · small test sets · rule-based extraction (product detection is approximate; the 'Other condition' bucket catches unseen wording) · the supplier and date columns are generated · no supplier ranking or risk score is produced because there is no documented methodology or enough data for one.

## Privacy and responsible use
No personal data. For real emails, anonymise names, addresses, phone numbers and reference numbers first and obtain permission. Model outputs can be wrong; always review before acting.

## Acknowledgements
- Code, dataset generator, rules and documentation were drafted with AI assistance (Claude, Anthropic) and reviewed by the team - please state this in the report.
- Libraries: pandas, NumPy, scikit-learn, Streamlit, Plotly; PyTorch and Hugging Face Transformers for the optional neural models.
- Pretrained models: `xlm-roberta-base` (Conneau et al., 2020) and `distilbert-base-uncased` (Sanh et al., 2019, "DistilBERT, a distilled version of BERT"), loaded from the Hugging Face Hub; fine-tuned here on our synthetic data.
- No external LLM API is used for any of the approaches.
