# Running the Spam Email Detector

Everything you need to run this project locally, from a fresh clone to
using the web UI. If a step is unclear, cross-link to
[`docs/00-prerequisites.md`](docs/00-prerequisites.md) for the terminal /
Python / virtualenv basics.

---

## TL;DR

```bash
workon spam-email                   # or: source .venv/bin/activate
pip install -r requirements.txt
python src/normalize.py             # once, builds data/processed/normalized.csv
python src/train.py                 # once, builds models/naive_bayes.pkl
python src/evaluate.py              # optional, refreshes reports/figures/*.png
python src/app.py                   # launch the web UI, then open http://127.0.0.1:5000
```

Skip to [Section 5](#5-launch-the-web-ui) if you already have the model
trained and just want to run the app.

---

## 1. Set up the environment

**Requirements**

- Python 3.10 or newer (developed on 3.12).
- A virtualenv tool (`virtualenvwrapper` recommended, or the built-in
  `venv`).

**Create the venv (once)**

```bash
# Option A - virtualenvwrapper
mkvirtualenv spam-email

# Option B - built-in venv
python3 -m venv .venv
```

**Activate the venv (every new terminal)**

```bash
workon spam-email                   # if you used virtualenvwrapper
# OR
source .venv/bin/activate           # if you used venv
```

Your prompt should now show `(spam-email)` or `(.venv)`.

**Install dependencies**

```bash
pip install -r requirements.txt
```

This installs four libraries:

| Package | Used for |
|---|---|
| `numpy` | Dense per-class log-probability tables + IDF vector inside `classifier.py`. |
| `pandas` | Reading and merging the three raw CSVs in `normalize.py`. |
| `matplotlib` | Drawing the six evaluation plots in `evaluate.py`. |
| `flask` | Serving the web UI and JSON endpoints from `app.py`. |

The Naive Bayes math is still hand-coded — no scikit-learn.

---

## 2. Build the dataset

```bash
python src/normalize.py
```

Reads the three raw CSVs in `data/raw/`, unifies the schemas, deduplicates
across sources, and writes `data/processed/normalized.csv` (~15,563 rows).
Expected output:

```
Loading sources...
  [ok]   emails.csv: 5728 usable rows
  [ok]   spam.csv: 5572 usable rows
  [ok]   spam_ham_dataset.csv: 5155 usable rows

Total rows before deduplication: 16455
Total rows after deduplication:  15563
  spam (1): 3469
  ham  (0): 12094
```

You only need to do this once (or again if you add a new CSV to
`data/raw/` and edit `SOURCES` in `normalize.py`).

---

## 3. Train the model

```bash
python src/train.py
```

Takes ~30–60 seconds. Prints test-set metrics and the top spam- and
ham-indicative words, then writes `models/naive_bayes.pkl` (~2.8 MB).
Expected metrics:

| Metric | Value |
|---|---|
| Accuracy | 95.05% |
| Precision | 83.85% |
| Recall | 95.72% |
| F1 | 0.8939 |
| ROC-AUC | 0.9887 |

You only need to re-train if you change the data, the tokenizer, or a
hyperparameter (`alpha`, `sublinear_tf`, `smooth_idf`).

---

## 4. (Optional) Regenerate evaluation plots

```bash
python src/evaluate.py
```

Rebuilds all six PNGs under `reports/figures/`:

- `01_data_split.png` — training / test bar chart, split by class.
- `02_confusion_matrix.png` — TP / FP / FN / TN counts at threshold 0.5.
- `03_metrics_bar.png` — accuracy / precision / recall / F1 at threshold 0.5.
- `04_metrics_vs_threshold.png` — how each metric moves as the threshold
  sweeps 0 → 1.
- `05_roc_curve.png` — ROC curve with AUC annotation.
- `06_score_histogram.png` — P(spam) distribution for actual ham vs actual
  spam.

These are surfaced in the web UI's **Metrics** page (`/metrics`).

---

## 5. Launch the web UI

```bash
python src/app.py
```

You should see:

```
 * Serving Flask app 'app'
 * Debug mode: off
 * Running on http://127.0.0.1:5000
```

Open **http://127.0.0.1:5000** in any browser. Press `Ctrl+C` in the
terminal to stop the server.

### Tour of the UI

The page has a small **model info card** at the top (vocab size, spam
prior, alpha, model file size, trained-at timestamp), a **☀/☾ dark-mode
toggle**, a **Metrics →** link, and four tabs:

#### 🔍 Classify

Paste an email body → click **Classify** (or press Cmd/Ctrl+Enter).

You see:

1. A verdict badge (**SPAM** / **HAM**) with `P(spam)` and the active
   threshold.
2. Probability bars for spam and ham.
3. A **threshold sparkline** — 19 vertical ticks colored to show what
   the classification would be at thresholds 0.05, 0.10, …, 0.95, with
   the current threshold marked.
4. **In-vocab / OOV counts** and a sample of out-of-vocabulary tokens.
5. **Highlighted tokens** — the email body echoed back with each word
   tinted red (pushes toward SPAM) or green (pushes toward HAM), opacity
   scaling with strength.

Additional controls in this tab:

- **Threshold slider** (0.05 – 0.95) — moves the SPAM cutoff. Sparkline
  and verdict update immediately.
- **Live classify** checkbox — reclassifies as you type (350 ms
  debounce).
- **Copy link** — encodes the current text and threshold in the URL hash
  so you can share a specific classification. Opening such a URL
  auto-populates and re-classifies.

#### 📚 Batch

Paste one email per line, pick a threshold, click **Classify all**. You
get a table with a colored verdict badge, `P(spam)`, and the truncated
text for each line.

You can also **upload a `.txt` or `.eml` file**; the app reads its
contents and shows the classification on the Classify tab (with the
top-pushers and math cards populated).

#### 🌐 Top Words

Two lists of 30 words each: the most spam-indicative and the most
ham-indicative *globally* (across the whole vocabulary). Interesting
artifacts show up here — for instance the ham list is dominated by
Enron corporate jargon (`enron`, `kaminski`, `hpl`) because that's most
of our training corpus.

#### 🕘 History

The last 50 classifications you ran, kept in your browser's local
storage. Click a row to replay that exact input and threshold on the
Classify tab. **Clear** wipes the list.

#### 📊 Metrics (separate page)

The **Metrics →** link (top-right) opens `/metrics` — the six evaluation
PNGs rendered inline in a grid. Regenerate them any time with
`python src/evaluate.py`.

---

## 6. Use the CLI instead

```bash
python src/predict.py "Win a FREE iPhone now!"
# [HAM   P(spam)=0.010]  Win a FREE iPhone now!

python src/predict.py "Cheap viagra cialis online no prescription buy now"
# [SPAM  P(spam)=1.000]  Cheap viagra cialis online no prescription...

python src/predict.py --threshold 0.3 "Win a FREE iPhone now!"

# One email per stdin line:
cat sample_emails.txt | python src/predict.py
```

Flags:

- `--threshold FLOAT` — P(spam) cutoff (default 0.5).
- `--model PATH` — load a model from a non-default path.

---

## 7. JSON API (for scripts and integrations)

While `python src/app.py` is running, the following endpoints are
available on port 5000:

| Method | Path | Body / Query | Returns |
|---|---|---|---|
| `POST` | `/classify` | `{"text": "...", "threshold": 0.5}` | verdict + full `explain` |
| `POST` | `/batch-classify` | `{"texts": ["...", "..."], "threshold": 0.5}` | table of verdicts |
| `POST` | `/upload` | multipart `file=…`, `threshold=…` | verdict + `explain` + filename |
| `GET`  | `/model-info` | — | vocab size, priors, alpha, model file metadata |
| `GET`  | `/top-words?k=30` | `k` up to 200 | global most-indicative words |
| `GET`  | `/metrics` | — | HTML page of plot images |
| `GET`  | `/metrics/<name>` | — | one PNG |

Example:

```bash
curl -s -X POST http://127.0.0.1:5000/classify \
     -H 'Content-Type: application/json' \
     -d '{"text": "Cheap viagra online", "threshold": 0.5}'
# {"verdict":"SPAM","p_spam":1.0,"p_ham":6.6e-28,"threshold":0.5,
#  "explain":{"in_vocab_count":3,"oov_count":0,"top_pos":[...],...}}
```

---

## 8. Troubleshooting

**`ModuleNotFoundError: No module named 'flask'`**
You forgot `pip install -r requirements.txt`, or your venv isn't
activated. Run `workon spam-email` and re-install.

**`ModuleNotFoundError: No module named 'classifier'`**
You ran the script from inside `src/` instead of the project root. Always
launch from the project root: `python src/train.py`.

**`Address already in use` / `Port 5000 is in use`**
A previous copy of the app is still listening on 5000, or on macOS the
system AirPlay Receiver uses 5000. Find and stop the offender:

```bash
ss -ltnp | grep :5000       # Linux
lsof -i :5000               # macOS
pkill -f 'python src/app.py'
```

Or edit the last line of `src/app.py` to use a different port, e.g.
`app.run(host="127.0.0.1", port=5001)`.

**The web app fails with "Model not found"**
`models/naive_bayes.pkl` doesn't exist yet. Run `python src/train.py`.

**Predictions look wildly overconfident on short inputs**
Naive Bayes multiplies per-word likelihoods, so probabilities saturate
at ~0 or ~1 quickly. This is expected. See
[`docs/09-faq.md`](docs/09-faq.md#why-does-an-obviously-spammy-short-message-show-up-as-ham).

**Weird tokens like `enron`, `kaminski`, `hpl` dominate the top-ham list**
Not a bug — the training data is ~70% Enron corporate email, so the
model has learned "Enron-jargon = ham" as a side effect. Adding more
diverse ham data would help. Discussed in
[`docs/09-faq.md → How do I make it more accurate?`](docs/09-faq.md#how-do-i-make-it-more-accurate).

---

## 9. Where things are

| Path | Purpose |
|---|---|
| `data/raw/` | Original CSVs — do not edit. |
| `data/processed/normalized.csv` | Built by `normalize.py`. |
| `models/naive_bayes.pkl` | Built by `train.py`. |
| `reports/figures/*.png` | Built by `evaluate.py`. |
| `src/classifier.py` | The TF-IDF Naive Bayes model + `explain()`. |
| `src/normalize.py` | CSV cleaner. |
| `src/train.py` | Trainer. |
| `src/predict.py` | CLI. |
| `src/evaluate.py` | Plot generator. |
| `src/app.py` | Flask web UI (8 endpoints). |
| `src/templates/*.html` | Server-rendered pages. |
| `src/static/*.{css,js}` | Client-side UI. |
| `backup/frontend-v1/` | Snapshot of the previous single-page UI. |
| `docs/` | Guides, from beginner-friendly to algorithm-deep-dive. |

---

## 10. Where to go next

- **Never used Python or a terminal before?** →
  [`docs/00-prerequisites.md`](docs/00-prerequisites.md).
- **Want the plain-English explanation of how the model decides?** →
  [`docs/03-how-it-works.md`](docs/03-how-it-works.md).
- **Want the math?** →
  [`docs/05-algorithm-deep-dive.md`](docs/05-algorithm-deep-dive.md).
- **Where in the code does X happen?** →
  [`docs/04-codebase-walkthrough.md`](docs/04-codebase-walkthrough.md).
- **What do the evaluation plots mean?** →
  [`docs/06-data-and-evaluation.md`](docs/06-data-and-evaluation.md).
- **Something confusing?** →
  [`docs/07-glossary.md`](docs/07-glossary.md) or
  [`docs/09-faq.md`](docs/09-faq.md).
