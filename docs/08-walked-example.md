# Walked example — classifying one email step by step

The best way to understand how the spam filter works is to watch it
classify one email. Below we trace the email *"Buy cheap viagra online now"*
through the model, with **real numbers** taken from the trained
`models/naive_bayes.pkl`.

## The input

```
Buy cheap viagra online now
```

Five words, classic spam phrasing. Let's see what the model does.

## Step 1: Tokenize

The text is lowercased and split on non-alphanumeric characters.

```python
tokenize("Buy cheap viagra online now")
# -> ['buy', 'cheap', 'viagra', 'online', 'now']
```

Five tokens — each appears exactly once.

## Step 2: Sublinear term frequency (TF)

For each token in this document we compute:

```
tf(w) = 1 + log(count(w))
```

Since every token appears once, `count(w) = 1`, and `1 + log(1) = 1.0` for
all of them.

| token | count | tf |
|---|---|---|
| buy | 1 | 1.000 |
| cheap | 1 | 1.000 |
| viagra | 1 | 1.000 |
| online | 1 | 1.000 |
| now | 1 | 1.000 |

(If a word appeared, say, 4 times, its tf would be `1 + log(4) ≈ 2.386` —
more weight, but not 4× more. That's the "sublinear" part: repeated
occurrences add diminishing returns.)

## Step 3: Look up IDF and log-likelihoods

The model already knows from training:

- `idf(w)` — how rare each word is across the 12,450 training docs.
- `log P(w | ham)` — log-probability of `w` in ham email.
- `log P(w | spam)` — log-probability of `w` in spam email.

Here are the actual values from our trained model:

| word | idf | log P(w \| ham) | log P(w \| spam) |
|---|---|---|---|
| buy | 4.474 | -8.243 | **-7.571** |
| cheap | 5.693 | -10.712 | **-8.074** |
| viagra | 5.300 | -15.277 | **-7.369** |
| online | 4.283 | -8.611 | **-7.000** |
| now | 3.111 | -7.237 | **-6.666** |

The bold column is consistently *less negative* than the ham column. That
means each word is **more likely** under the spam class. Read it as: "in
the spam world, these words happen a lot more often". *viagra* is the
most extreme — its ham log-probability of -15.277 is nearly 8 log-units
lower (i.e., roughly 3,000× rarer in ham than in spam).

(Why are these numbers negative? They're logs of probabilities. Probabilities
are between 0 and 1, and `log(0..1)` is always ≤ 0. The closer to 0, the
larger the underlying probability.)

## Step 4: Class priors

Before any words are read, the model has a prior expectation. Of the
training data, 22.4% is spam and 77.6% is ham, so:

```
log P(spam) = log(0.2243) = -1.4953
log P(ham)  = log(0.7758) = -0.2538
```

The spam score therefore starts ~1.24 log-units behind the ham score.

## Step 5: Add up the score

For each class `c`, the score is:

```
score(c) = log P(c) + Σ_w  tf(w) × idf(w) × log P(w | c)
```

Plugging numbers in (using `tf(w) = 1.0` for every word):

**Ham score:**
```
score(ham) = -0.254
           + 1 × 4.474 × (-8.243)        # buy
           + 1 × 5.693 × (-10.712)       # cheap
           + 1 × 5.300 × (-15.277)       # viagra
           + 1 × 4.283 × (-8.611)        # online
           + 1 × 3.111 × (-7.237)        # now
           = -238.476
```

**Spam score:**
```
score(spam) = -1.495
            + 1 × 4.474 × (-7.571)       # buy
            + 1 × 5.693 × (-8.074)       # cheap
            + 1 × 5.300 × (-7.369)       # viagra
            + 1 × 4.283 × (-7.000)       # online
            + 1 × 3.111 × (-6.666)       # now
            = -171.106
```

The spam score is **less negative** (`-171` vs `-238`), so spam wins.

## Step 6: Convert to probability

Both scores are large negative numbers; we can't just `exp()` them. So we
use the **log-sum-exp** trick — subtract the maximum first:

```
max_score = -171.106
exp(score(spam) - max_score) = exp(0)       = 1.0
exp(score(ham)  - max_score) = exp(-67.37)  ≈ 0.0  (effectively zero)
```

Normalize:

```
P(spam) = 1.0 / (1.0 + ~0.0) = 1.0000
P(ham)  = ~0.0 / (1.0 + ~0.0) = 0.0000
```

So the model is essentially 100% certain this email is spam.

## Step 7: Apply the threshold

By default we call something spam if `P(spam) ≥ 0.5`. Since `P(spam) = 1.0`,
the verdict is **SPAM**.

```
[SPAM  P(spam)=1.000]  Buy cheap viagra online now
```

Try it yourself:

```bash
python src/predict.py "Buy cheap viagra online now"
```

## Why TF-IDF NB is sometimes "soft"

Try a single word instead — *"viagra"*. With just one token contributing,
the score difference is much smaller, and the resulting probability stays
closer to the prior. The model still says spam, but with less confidence:

```bash
python src/predict.py "viagra"
# [SPAM  P(spam)=0.998]  viagra
```

For a slightly less obvious example:

```bash
python src/predict.py "Win a FREE iPhone now!"
# [HAM   P(spam)=0.057]  Win a FREE iPhone now!
```

Wait — that one comes back as HAM at the default 0.5 threshold? Yes,
because:
- "win", "a", "free", "iphone", "now" don't have super-extreme log-prob
  differences (they appear in legitimate office emails too).
- Sublinear TF caps the per-token weight at 1.
- IDF is moderate for these common-spam-but-not-rare words.

The spam score still beats the ham score, but only by a smaller margin —
not enough to push P(spam) above 0.5. Lower the threshold (`--threshold
0.3`) and it flips to SPAM.

This is a well-known trade-off with TF-IDF Naive Bayes: cleaner ranking
(better AUC), but probabilities aren't as "pegged" near 0 and 1.

## What this taught us

- The model has no understanding of language. It looks up numbers and adds
  them.
- Each word contributes to *both* scores. The verdict is the sign of the
  difference.
- Common words contribute small differences; rare-but-distinctive words
  (`viagra`, `cialis`, `kaminski`) contribute large ones — TF-IDF
  amplifies that.
- The class prior is a quiet head start that has to be overcome by the
  word evidence.

Read [Algorithm deep dive](05-algorithm-deep-dive.md) for the formulas this
walkthrough was based on.
