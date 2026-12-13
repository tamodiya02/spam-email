# Getting started

Everything you need to run this project locally.

## What you need

- **Python 3.12** (3.10+ should work; the project was developed on 3.12).
- **Git** (only if you're cloning the repo).
- A virtualenv tool. We assume `virtualenvwrapper` because that's how the
  project was built — but plain `venv` works too.

## 1. Clone & enter

```bash
git clone <this-repo-url> spam-email
cd spam-email
```

If the project is already on your machine, just `cd` into the folder.

## 2. Make a virtual environment

A virtualenv is just an isolated copy of Python so the libraries we install
don't pollute your system Python.

**With virtualenvwrapper (recommended):**

```bash
mkvirtualenv spam-email
workon spam-email
```

In any future terminal session, run `workon spam-email` once before you start.

**Or with plain venv:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

This pulls in the four packages the project needs:

- **numpy** — used inside `classifier.py` to store the per-class
  log-probability tables and the IDF vector, so fit/predict are vectorized.
- **pandas** — used by `normalize.py` to read, clean, and dedupe the raw
  CSVs.
- **matplotlib** — used by `evaluate.py` to draw the evaluation plots.
- **flask** — used by `app.py` to serve the HTML/JS web UI.

The Naive Bayes algorithm itself is still hand-coded — no scikit-learn,
no other ML library. numpy/pandas just provide the array storage and data
wrangling.

## 4. Build the dataset

```bash
python src/normalize.py
```

This reads the three raw CSVs in `data/raw/`, cleans them, and writes one
unified file at `data/processed/normalized.csv`. You should see something
like:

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

## 5. Train the model

```bash
python src/train.py
```

You'll see metrics on the test set and a list of "spam-indicative" words.
A new file appears at `models/naive_bayes.pkl` — that's the trained model.

This usually takes about 30–60 seconds.

## 6. Predict from the command line

```bash
python src/predict.py "Win a FREE iPhone now!"
# [HAM   P(spam)=0.057]  Win a FREE iPhone now!

python src/predict.py "Cheap viagra cialis online no prescription buy now"
# [SPAM  P(spam)=1.000]  Cheap viagra cialis online no prescription...

python src/predict.py "Hey, are we still on for lunch tomorrow?"
# [HAM   P(spam)=0.000]  Hey, are we still on for lunch tomorrow?
```

> Note: TF-IDF NB gives less extreme probabilities than count-based NB,
> especially on short inputs. Use `--threshold 0.3` to flag less-confident
> spam:

```bash
python src/predict.py --threshold 0.3 "Win a FREE iPhone now!"
```

You can also pipe text from a file:

```bash
cat sample_email.txt | python src/predict.py
```

## 7. Launch the web app

```bash
python src/app.py
```

Open `http://127.0.0.1:5000` in any browser.
Paste an email body, click **Classify**, and you'll see the verdict with the
predicted spam probability.

The page has:

- A multiline textbox for the email body.
- A threshold slider — drag right to be stricter, drag left to flag
  weaker spam signals (useful for short snippets).
- A verdict panel and probability bars.
- Five clickable example emails.

To stop the app, press `Ctrl+C` in the terminal where it's running.

## 8. Generate evaluation plots

```bash
python src/evaluate.py
```

Six PNG plots get saved to `reports/figures/`. See
[Data and evaluation](06-data-and-evaluation.md) for what each one means.

## Troubleshooting

**`ModuleNotFoundError: No module named 'classifier'`**
You ran the script from inside `src/` instead of the project root. Always run
scripts from the project root: `python src/train.py`.

**`ModuleNotFoundError: No module named 'flask'`**
You forgot `pip install flask`, or you're not in the venv. Run
`workon spam-email` first.

**The web app says "Model not found"**
You haven't run `python src/train.py` yet, or the model file got deleted.
Run training again from the project root.

**Port 5000 is in use**
Another copy of the app is still running (or macOS AirPlay uses 5000). Find
it with `ps aux | grep app.py` and kill it, or edit the `app.run(...)` line
in `src/app.py` to use a different port.

**Predictions seem too soft**
TF-IDF NB intentionally gives lower P(spam) for short inputs (the math
shrinks per-word evidence by the IDF factor). Lower the threshold via the
slider in the app, or pass `--threshold 0.3` on the CLI.
