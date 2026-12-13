# FAQ

Common newcomer questions, answered.

## Using the project

### Can I use this on my actual email account?

No — the app is a teaching demo, not a real spam filter. You paste text
into a textbox; it doesn't read your inbox. Hooking it to a mail provider
(Gmail, Outlook, IMAP) would require additional code that's outside the
scope of this project.

### Why does an obviously spammy short message show up as HAM?

TF-IDF Naive Bayes intentionally produces *softer* probabilities than
plain count-based NB. For very short texts there isn't enough word evidence
to overcome the prior (the model knows ~78% of training email is ham).

Two fixes:

1. Lower the threshold. The web app has a slider; the CLI takes
   `--threshold 0.3`.
2. Provide more text. A full email body always classifies more confidently
   than a single sentence.

### Can I retrain on my own emails?

Yes. The pipeline is fully scripted:

1. Put your CSV in `data/raw/` with columns including a label (spam/ham or
   0/1) and a text body.
2. Open `src/normalize.py` and add an entry to the `SOURCES` list with a
   mapper function (one already exists for each shipped CSV — copy the
   pattern).
3. Run `python src/normalize.py` to merge.
4. Run `python src/train.py` to train and save a new model.

The web app and CLI will pick up the new model automatically — no code
changes needed.

### How do I make it more accurate?

A few things you could try, roughly in order of effort:

- **More data.** The current dataset is dominated by Enron emails, so the
  model partly learns "is this an Enron email?". Adding diverse ham
  sources would help generalize.
- **Tune the threshold.** Look at
  `reports/figures/04_metrics_vs_threshold.png` and pick the threshold that
  maximizes F1 (or whichever metric matters for your use case).
- **Stop-words and stemming.** The tokenizer is deliberately simple. You
  could add a list of stop-words to skip ("the", "and", "to", ...) or
  collapse word forms ("running" → "run").
- **Different `alpha`.** Increasing Laplace smoothing past 1.0 makes the
  classifier more conservative; decreasing it can help when your data is
  large.
- **Bigger model class.** Naive Bayes is a strong baseline but
  fundamentally limited. Logistic regression or SVMs would do a bit better
  on this dataset; deep learning would do *much* better — but requires
  PyTorch (or similar) and breaks the "algorithm hand-coded from scratch"
  rule of this project.

### Can I deploy this to a server?

The Flask app in `src/app.py` binds to `127.0.0.1:5000` by default. For a
quick public exposure change the last line to `app.run(host="0.0.0.0",
port=5000)`, or put a production WSGI server (gunicorn, uwsgi) in front of
it. Don't expose this as a serious spam filter — see the next answer.

### Is this safe to use in production?

No. This is a teaching project. Real spam filters use:

- Sender reputation, IP reputation, SPF/DKIM/DMARC.
- URL/link analysis.
- Image OCR.
- Header parsing.
- Deep-learning models trained on hundreds of millions of emails.
- Continuous adversarial updates, because spammers adapt.

This project is good for learning Naive Bayes; it would be a bad spam
filter in 2026.

## How it works

### Why no scikit-learn?

So you can read every line of the algorithm and understand it. scikit-learn
is faster, has more features, and you should use it for real work. But
"sklearn does it for you" is a poor learning exercise. With this code you
can put a `print()` anywhere and watch the algorithm run.

(numpy and pandas *are* used — numpy for the dense log-probability tables
inside `classifier.py`, pandas for the data-cleaning pipeline in
`normalize.py`. Those are storage and I/O conveniences. The math of Naive
Bayes — Bayes' rule, the log-likelihood sum, the Laplace smoothing,
log-sum-exp — is still spelled out in the source.)

### Why is the model file 3.3 MB?

It's two probability tables (one per class), each containing a
`log P(word | class)` value for every word in the 66,110-word vocabulary,
plus the IDF table. About 200K floats. Much smaller than a neural network,
much larger than a hand-coded rule list.

### Does this learn? Like a human?

No — and yes, depending on what you mean. It doesn't understand language
in the way you do. It can't reason, generalize to a new dialect, or
handle sarcasm. But it does **adjust its parameters** based on labelled
examples — the broad sense of the word "learn" in machine learning. It's
closer to "fitting a curve through data points" than to "learning the
concept of spam".

### Why is it called *Naive* Bayes?

Because it pretends each word's probability is independent of every other
word's. In real spam, "free" and "iPhone" co-occur far more often than
chance — that's a clear violation of independence. The algorithm doesn't
care; it gets surprisingly good results anyway.

### What does TF-IDF actually do?

It re-weights words so that:

- Words that appear in many documents (everyday words like *the*, *and*)
  count for less.
- Words that appear in few documents (rare-but-distinctive like *viagra*,
  *kaminski*) count for more.

Read [How it works](03-how-it-works.md) for the friendly explanation,
or [Algorithm deep dive](05-algorithm-deep-dive.md) for the formulas.

### What's a "false positive" and why is it the worst kind of mistake?

- **False positive (FP)** = a real email wrongly tagged spam → the user
  misses an important message.
- **False negative (FN)** = a spam email wrongly tagged ham → annoying
  but recoverable.

For inbox filters, FPs are much costlier than FNs. That's why we care
about *precision* (how often a "spam" verdict is correct) and why you
might want to raise the threshold from 0.5 to 0.8 in practice.

## Code & files

### Why are there three CSVs in `data/raw/`?

Each is a public spam-classification dataset:

- `emails.csv` — Enron emails (long, English, business)
- `spam.csv` — UCI SMS spam (short, English, mobile)
- `spam_ham_dataset.csv` — a second cut of the Enron data with cleaner
  preprocessing

We merge them so the model sees both long and short examples and a wider
variety of writing styles.

### Why is the text in `normalized.csv` already lowercase-ish?

It isn't, actually — `normalize.py` strips a leading `Subject:` and
collapses whitespace, but doesn't lowercase. Lowercasing happens later in
`tokenize()` (in `src/classifier.py`).

### Why does the script say "Saved model -> models/naive_bayes.pkl"?

It saved the trained Python object using `pickle`. To load it back later
(in `predict.py` or `app.py`):

```python
with open("models/naive_bayes.pkl", "rb") as f:
    model = pickle.load(f)
```

This is convenient but **not safe** to load pickle files from untrusted
sources — pickle can execute arbitrary code on load. For our own training
output, it's fine.

### Why are there `.pyc` files / a `__pycache__` folder?

Python compiles your source files to bytecode and caches them in
`__pycache__` for faster subsequent runs. You can delete the folder
anytime; Python will regenerate it.

## Stuck? Where to look next

- **Setup problems:** [Getting started → Troubleshooting](02-getting-started.md#troubleshooting).
- **What does this jargon mean?** [Glossary](07-glossary.md).
- **How does the algorithm work?** [How it works](03-how-it-works.md) →
  [Walked example](08-walked-example.md) → [Algorithm deep dive](05-algorithm-deep-dive.md).
- **What do the plots mean?** [Data and evaluation](06-data-and-evaluation.md).
