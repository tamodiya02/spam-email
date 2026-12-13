# Spam Email Detector

A **TF-IDF weighted Multinomial Naive Bayes** spam classifier with a Flask
web UI on top. The algorithm is hand-coded — no scikit-learn — but numpy
stores the per-class log-probability tables for fast vectorized scoring,
and pandas drives the data-cleaning pipeline.

The web UI has four tabs (Classify / Batch / Top Words / History) plus a
metrics page, and shows *why* each classification happened — per-token
contributions, color-coded highlights over the input, and the full
log-prior + log-likelihood math. See [RUNNING.md](RUNNING.md) for a
click-by-click tour of what each tab does.

- **Algorithm:** TF-IDF features (sublinear TF × smoothed IDF) fed into
  Multinomial Naive Bayes with Laplace smoothing.
- **Training data:** ~15.5K labelled emails (Enron + UCI SMS + a second
  Enron cut).
- **Test results (3,113 held-out emails, threshold 0.5):**

  | Metric | Value |
  |---|---|
  | Accuracy | 95.05% |
  | Precision | 83.85% |
  | Recall | 95.72% |
  | F1 | 0.8939 |
  | ROC-AUC | 0.9887 |

## Quick start

```bash
workon spam-email                          # activate virtualenv
pip install -r requirements.txt            # one-time dependency install
python src/normalize.py                    # build data/processed/normalized.csv
python src/train.py                        # train and save models/naive_bayes.pkl
python src/predict.py "free iphone now!"   # one-shot CLI prediction
python src/app.py                          # launch the Flask web UI on :5000
python src/evaluate.py                     # regenerate evaluation plots
```

## Documentation

Start at [`docs/README.md`](docs/README.md). It links every guide in
recommended reading order — beginner explanations through technical deep
dives.

If you've never seen this code before, the fastest path is:

1. [What is this?](docs/01-what-is-this.md) (5 min, plain English)
2. [Getting started](docs/02-getting-started.md) (run it locally)
3. [How it works](docs/03-how-it-works.md) (the algorithm, no math)

## Project layout

| Path | Purpose |
|---|---|
| `data/raw/` | Original CSVs (don't modify) |
| `data/processed/` | Cleaned, merged dataset |
| `models/` | Pickled trained model |
| `reports/figures/` | Evaluation plots (PNG) |
| `src/` | All Python source |
| `docs/` | Documentation (start here) |
