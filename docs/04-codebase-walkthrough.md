# Codebase walkthrough

A file-by-file tour. Use this when you want to know "where in the code does X
happen".

## Project layout

```
spam-email/
├── data/
│   ├── raw/                     # Original CSVs (don't modify)
│   │   ├── emails.csv
│   │   ├── spam.csv
│   │   └── spam_ham_dataset.csv
│   └── processed/
│       └── normalized.csv       # Cleaned, merged dataset (built by normalize.py)
├── models/
│   └── naive_bayes.pkl          # Pickled trained model (built by train.py)
├── reports/
│   └── figures/                 # Evaluation plots (built by evaluate.py)
└── src/
    ├── __init__.py
    ├── classifier.py            # The TF-IDF Naive Bayes algorithm + explain()
    ├── normalize.py             # CSV cleaning + merging
    ├── train.py                 # Train + save model
    ├── predict.py               # CLI inference
    ├── evaluate.py              # Generate plots
    ├── app.py                   # Flask web UI (8 endpoints)
    ├── templates/
    │   ├── index.html           # Tabbed UI (Classify / Batch / Top Words / History)
    │   └── metrics.html         # Evaluation-plots page
    └── static/
        ├── style.css            # Styling (light + dark themes)
        └── app.js               # Vanilla-JS SPA
```

## src/classifier.py

The model itself. The algorithm is hand-coded — no scikit-learn — but
numpy stores the per-class log-probability tables (`(n_classes, vocab_size)`
arrays) and the IDF vector, so fit and predict are vectorized.

| Function / class | Job |
|---|---|
| `tokenize(text)` | Lowercase, then split on non-alphanumerics. `"Win a FREE iPhone!"` becomes `["win", "a", "free", "iphone"]`. |
| `train_test_split(X, y, ...)` | Shuffle data with a fixed random seed (so results are reproducible) and chop off 20% as the test set. |
| `class NaiveBayesSpamClassifier` | The model — TF-IDF weighted Multinomial Naive Bayes with Laplace smoothing. |
| `   .fit(X, y)` | Tokenize, build vocab + document frequencies, compute IDF, accumulate per-class TF-IDF "pseudo-counts", then store class log-priors and per-word log-likelihoods. |
| `   ._doc_features(text)` | Return `(token_indices, tf_values)` restricted to in-vocab tokens. |
| `   .predict_log_scores(text)` | Compute the document's TF, weight it by the training-time IDF, and sum `tf × idf × log P(w | c)` for each class. |
| `   .predict_proba(text)` | Convert log-scores into normalized probabilities via log-sum-exp. |
| `   .predict(text, threshold=...)` | Return the class label. With a threshold, applied as `P(spam) >= threshold`. |
| `   .explain(text, top_k=10)` | Per-token contribution breakdown used by the web UI. Returns log-priors, log-likelihood sums, log-scores, softmax probabilities, and the top_k words pushing each direction. |
| `   .top_words(top_k=30)` | Globally most spam- and ham-indicative words by `log P(w|spam) - log P(w|ham)`. |
| `evaluate(y_true, y_pred)` | Compute accuracy, precision, recall, F1, and the confusion matrix. |

If you want the math, jump to
[Algorithm deep dive](05-algorithm-deep-dive.md).

## src/normalize.py

Cleans and merges the three raw CSVs into one consistent dataset.

The three sources have different schemas:

| File | Label column | Text column |
|---|---|---|
| `emails.csv` | `spam` (1/0) | `text` |
| `spam.csv` | `Category` (ham/spam) | `Message` |
| `spam_ham_dataset.csv` | `label_num` (0/1) | `text` |

The script:

1. Reads each file with the right encoding (`spam.csv` is latin-1).
2. Maps each row's label into a unified 0 / 1.
3. Cleans the text: strips a leading `Subject:` prefix, collapses whitespace.
4. Drops empty texts and unrecognized labels.
5. Drops exact duplicates across all three files.
6. Writes `data/processed/normalized.csv` with columns `text, label, source`.

## src/train.py

The training entry point.

What it does, in order:

1. Loads `data/processed/normalized.csv` into two parallel lists `X` (texts)
   and `y` (labels).
2. Calls `train_test_split` with `seed=42` (so the evaluator can reconstruct
   the same test set without saving anything to disk). 80% is used to fit,
   20% is held out for evaluation.
3. Creates `NaiveBayesSpamClassifier(alpha=1.0, sublinear_tf=True,
   smooth_idf=True)` and calls `.fit()`.
4. Predicts on the test set, calls `evaluate()`, and prints the metrics.
5. Lists the most "spam-indicative" and "ham-indicative" words. These are
   useful sanity checks: spam words should look spammy, ham words should look
   like normal correspondence.
6. Saves the trained model to `models/naive_bayes.pkl` using `pickle`.

## src/predict.py

A small command-line wrapper.

- Loads `models/naive_bayes.pkl`.
- Accepts text either from command-line arguments or from stdin.
- Prints a one-line verdict per input: `[SPAM/HAM  P(spam)=...]  <text>`.
- Has a `--threshold` flag to tune precision vs recall.
- Has a `--model` flag if you want to load a model from a different path.

## src/app.py

A Flask web app with a tabbed UI (Classify / Batch / Top Words / History)
and a separate metrics page. All routes:

| Method & path | Purpose |
|---|---|
| `GET  /` | Main page — `templates/index.html`. |
| `GET  /metrics` | Renders the six evaluation PNGs from `reports/figures/`. |
| `GET  /metrics/<name>` | Serves an individual plot image. |
| `POST /classify` | Classify one text; returns verdict + full `explain` (per-token contributions, log-priors, log-likelihoods, log-scores, softmax). |
| `POST /batch-classify` | Classify a list of texts; returns a table of verdicts. |
| `POST /upload` | Multipart upload of a `.txt`/`.eml` file; same output as `/classify`. |
| `GET  /model-info` | Vocab size, class priors, alpha, model file size, trained-at timestamp. |
| `GET  /top-words?k=30` | Globally most spam- and ham-indicative words. |

Response shape for `/classify`:

```json
{
  "verdict": "SPAM",
  "p_spam": 0.9931, "p_ham": 0.0069, "threshold": 0.5,
  "explain": {
    "in_vocab_count": 7, "oov_count": 0, "oov_sample": [],
    "contributions": [ ... per-token records ... ],
    "top_pos": [...], "top_neg": [...]
  }
}
```

`explain` is computed by `NaiveBayesSpamClassifier.explain(text)` in
`classifier.py`. Each entry in `contributions` carries a signed weight —
positive pushes toward SPAM, negative toward HAM. The frontend uses this
signed weight to color-tint each word in the email body (red for spam,
green for ham, opacity scaling with strength).

The browser side is a small vanilla-JS SPA in `static/app.js`
(no framework). It manages the tabs, calls the JSON endpoints with
`fetch`, and updates the DOM. Styling and dark-mode variables live in
`static/style.css`.

## src/evaluate.py

Generates the six evaluation plots. It re-loads the dataset, re-splits with
the same seed (so the test set matches what `train.py` used), scores the test
set with the saved model, and writes PNGs to `reports/figures/`.

Each plot is described in
[Data and evaluation](06-data-and-evaluation.md).

## How the scripts depend on each other

```
normalize.py  ──►  data/processed/normalized.csv
                          │
                          ▼
                    train.py  ──►  models/naive_bayes.pkl
                          │              │
                          ▼              ▼
                  evaluate.py        predict.py / app.py
                          │
                          ▼
                  reports/figures/*.png
```

So the canonical workflow on a fresh checkout is:

```bash
python src/normalize.py    # build the dataset
python src/train.py        # train and save the model
python src/evaluate.py     # generate plots (optional)
python src/app.py          # run the web app
```
