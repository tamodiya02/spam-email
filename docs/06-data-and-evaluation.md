# Data and evaluation

Where the data comes from, what's in it, and how we measure success.

## Data sources

The project ships three CSVs in `data/raw/`. Each was downloaded from a
public spam-classification dataset.

| File | Origin | Rows | Notes |
|---|---|---|---|
| `emails.csv` | Subset of the Enron Email Dataset, labelled spam/ham. | 5,728 | Long emails; many include `Subject: ...` headers. |
| `spam.csv` | UCI SMS Spam Collection. | 5,572 | Short SMS messages, latin-1 encoded. |
| `spam_ham_dataset.csv` | A second cut of Enron with cleaner formatting. | 5,155 | Same source as `emails.csv`, different preprocessing. |

After cleaning and removing duplicates, we end up with **15,563 emails**:
12,094 ham + 3,469 spam (~3.5:1 imbalance).

## Schema of `data/processed/normalized.csv`

| Column | Type | Description |
|---|---|---|
| `text` | string | Email body, cleaned. (Lowercasing happens later, at tokenize time.) |
| `label` | int | 0 = ham, 1 = spam |
| `source` | string | Which input file the row came from. |

## Train / test split

`src/train.py` and `src/evaluate.py` use the same split for reproducibility:

- 80% train (12,450 emails)
- 20% test (3,113 emails)
- `seed=42`

The split is a simple shuffled cut — *not* stratified by class. Because the
shuffle is large and random, both halves end up with very similar class
proportions in practice.

## Metrics

The classifier outputs a probability `P(spam)`. Setting a threshold (default
0.5) turns it into a binary decision.

| Metric | Formula | Test value |
|---|---|---|
| **Accuracy** | (TP + TN) / total | 0.9505 |
| **Precision** | TP / (TP + FP) | 0.8385 |
| **Recall** | TP / (TP + FN) | 0.9572 |
| **F1** | 2 × precision × recall / (precision + recall) | 0.8939 |
| **ROC-AUC** | area under ROC curve | 0.9887 |

In English:

- **Precision** = "Of the emails I called spam, what fraction really are
  spam?" Higher precision means fewer legitimate emails get filtered.
- **Recall** = "Of all the actual spam, what fraction did I catch?" Higher
  recall means less spam left in your inbox.
- **F1** = harmonic mean of precision and recall — a single summary number.
- **ROC-AUC** = how well the model ranks emails. 0.5 is random, 1.0 is
  perfect; 0.9887 means the model almost perfectly separates the two
  classes.

## The plots

All six are in `reports/figures/`. Re-generate with `python src/evaluate.py`.

### 01_data_split.png

Stacked bar chart of ham vs spam in train and test. Useful for spotting
unintentional leakage or pathological imbalances. In our split both halves
look proportional.

### 02_confusion_matrix.png

```
                  Predicted
              ham     spam
Actual ham   2310     125
       spam    29     649
```

- **TP (649)** — spam correctly caught.
- **TN (2310)** — ham correctly let through.
- **FP (125)** — ham wrongly tagged spam — the costly mistake (you'd miss a
  real email).
- **FN (29)** — spam that slipped through — annoying but recoverable.

### 03_metrics_bar.png

A simple bar chart of accuracy / precision / recall / F1 at threshold 0.5.

### 04_metrics_vs_threshold.png

The most useful plot for picking a deployment threshold. As you raise the
threshold:

- **Precision** climbs — you only call something spam when very confident.
- **Recall** falls — some real spam now stays under the bar.
- **Accuracy** peaks somewhere in the middle.
- **F1** has a clear maximum, often near 0.5–0.6.

If false positives are very costly (you'd hate to send a friend's email to
spam), pick a higher threshold (e.g., 0.8). If you'd rather catch every
spam even at the cost of a few legit emails, pick lower (e.g., 0.3).

### 05_roc_curve.png

The ROC (Receiver Operating Characteristic) curve plots true-positive rate
(recall) vs false-positive rate as the threshold sweeps from high to low.
The area under (AUC) summarizes the model's ranking ability independent of
any specific threshold. Our AUC is 0.9887.

### 06_score_histogram.png

Histogram of `P(spam)` for true ham (green) and true spam (red), on a log
y-axis. Good models produce a "valley" between the two distributions: most
ham clusters near 0, most spam near 1. Ours does — most ham scores cluster
near zero, most spam scores cluster near one.

You'll notice the TF-IDF model puts a bit more mass in the middle of the
distribution than a pure count-based NB would — that's the side-effect of
IDF dampening per-word log-likelihood differences. It's why we sometimes
recommend lowering the threshold for short inputs.

## Sanity checks

`train.py` prints the top spam-indicative and ham-indicative words. They
should be human-recognizable. Ours look like:

- **Spam:** `viagra`, `biz`, `cialis`, `computron`, `macromedia`,
  `stationery`, `corel`, `paliourg`, `wiil`, `href`, `pills`,
  `projecthoneypot`, `oniine`, `squirrelmail` — clearly HTML-formatted
  marketing, pharma spam, and common spam-misspellings (`wiil` for "will",
  `oniine` for "online").
- **Ham:** `enron`, `kaminski`, `hpl`, `meter`, `daren`, `mmbtu`, `xls`,
  `stinson`, `crenshaw`, `sitara`, `ena`, `gibner`, `ees`, `ect`,
  `derivatives` — names and jargon from the Enron emails.

If the spam-indicative list looked like ordinary words, the model would be
suspect — possibly memorizing artifacts of the data rather than learning
the spam concept. The fact that ham-indicative words are *Enron-specific*
is a real warning: the model is partly learning "is this an Enron email?"
rather than pure ham vs spam. On a different inbox, performance would
likely be lower.

## Limitations to keep in mind

- **Two of three sources are the same Enron corpus**, so half the ham is
  one company's internal mail. The model leans on Enron-specific
  vocabulary (employee names, energy-trading jargon).
- **Class imbalance** (3.5:1 ham/spam) means accuracy is a slightly inflated
  metric — a "predict ham always" baseline would already get 78% accuracy.
  F1 and ROC-AUC are better headline numbers.
- **No header parsing.** The classifier sees raw body text and a stripped
  `Subject:` line. Real spam filters also use sender, headers, IPs, links.
- **No language detection.** Non-English emails will be mostly ignored
  (their tokens will be OOV).
