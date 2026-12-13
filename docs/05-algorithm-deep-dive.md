# Algorithm deep dive

The math behind `NaiveBayesSpamClassifier`. If formulas scare you, read
[How it works (friendly version)](03-how-it-works.md) first.

## Multinomial Naive Bayes

We want, for a given email document `d` and a candidate class `c` (here
`c ∈ {ham, spam}`):

```
P(c | d) ∝ P(c) × P(d | c)
```

The class with the larger `P(c | d)` wins. We don't need the constant of
proportionality (the denominator from Bayes' rule), since it's the same for
both classes and cancels out when we compare them.

Treating the document as a bag of words `d = (w₁, w₂, ..., wₙ)` and assuming
the words are conditionally independent given the class — the **naive**
assumption — gives:

```
P(d | c) = ∏ᵢ P(wᵢ | c)
```

Substituting back:

```
P(c | d) ∝ P(c) × ∏ᵢ P(wᵢ | c)
```

## Why log-space

Each `P(wᵢ | c)` is a small number. Multiplying thousands of them together
underflows to zero in floating-point. So we apply `log` and turn the product
into a sum:

```
log P(c | d) = log P(c) + Σᵢ log P(wᵢ | c)   + constant
```

## Estimating the class prior P(c)

This is just the fraction of training documents in class `c`:

```
P(c) = N_c / N
```

In code:

```python
self.class_log_prior[c] = math.log(class_doc_counts[c] / n_docs)
```

For our dataset: `P(ham) ≈ 0.776`, `P(spam) ≈ 0.224`.

## TF-IDF features

Instead of feeding raw word counts into the likelihood estimator, we use
TF-IDF weights so that common-but-uninformative words count for less and
rare-but-discriminative words count for more.

### Term frequency (TF)

We use the **sublinear** form:

```
tf(w, d) = 1 + log(count(w, d))
```

This dampens the contribution of words that appear many times in a single
document. `sublinear_tf=True` is the default; pass `sublinear_tf=False` to
the constructor if you want raw counts.

### Inverse document frequency (IDF)

We use the **smoothed** form (matches the default in scikit-learn's
`TfidfVectorizer`):

```
idf(w) = log( (N + 1) / (df(w) + 1) ) + 1
```

where:
- `N` is the number of training documents.
- `df(w)` is the number of training documents that contain `w`.

The +1s prevent division by zero for words that aren't in any training
document (impossible during fit, but useful for robustness) and keep IDF
strictly positive.

### Combining

For each word in each document we compute:

```
weight(w, d) = tf(w, d) × idf(w)
```

and use this as a "pseudo-count" wherever raw counts would otherwise appear.

## Estimating P(w | c) — Laplace smoothing on TF-IDF totals

We aggregate TF-IDF weights per class:

```
W(w, c) = Σ_{d ∈ class c} weight(w, d)
T(c)    = Σ_w W(w, c)
```

Then apply Laplace (add-`alpha`) smoothing:

```
P(w | c) = (W(w, c) + α) / (T(c) + α × |V|)
```

where `|V|` is the vocabulary size. With `α = 1` (the default) this is
classic add-one smoothing on the TF-IDF totals.

In code (in `fit`):

```python
denom = class_total[c] + self.alpha * V
for word in self.vocab:
    w_sum = bucket.get(word, 0.0)
    self.word_log_prob[c][word] = math.log((w_sum + self.alpha) / denom)
```

## Scoring at test time

For a test document `d` with sublinear TF `tf(t)`:

```
log P(c | d) ≈ log P(c) + Σ_t  tf(t) × idf(t) × log P(t | c)
```

restricted to tokens `t` in the training vocabulary. OOV terms are skipped —
they would contribute the same constant to every class anyway and cancel out.

In code:

```python
score = self.class_log_prior[c]
for w, tf_val in tf.items():
    if w in self.vocab:
        score += tf_val * self.idf[w] * self.word_log_prob[c][w]
```

## Converting log-scores back to probabilities

For the web UI we want a real probability `P(spam | d) ∈ [0, 1]`. Naively:

```
P(spam | d) = exp(score_spam) / (exp(score_spam) + exp(score_ham))
```

But each `exp(score)` could underflow. The standard trick is **log-sum-exp**:
subtract the max score before exponentiating.

```python
max_score = max(scores.values())
exps = {c: math.exp(s - max_score) for c, s in scores.items()}
total = sum(exps.values())
return {c: e / total for c, e in exps.items()}
```

This produces the same probabilities and is numerically stable.

## Tokenization

```python
def tokenize(text):
    text = text.lower()
    return re.findall(r"[a-z0-9']+", text)
```

We lowercase to merge `Free` and `free`, then keep alphanumerics and
apostrophes (so `don't` stays one token). Punctuation, HTML tags, and
non-Latin characters are split out as separators.

This is a deliberately simple tokenizer; in production you might add
stemming, stop-word removal, or subword units (BPE).

## Threshold tuning

`predict()` accepts an optional `threshold` parameter:

```python
if threshold is None:
    return max(scores, key=scores.get)
probs = self.predict_proba(text)
if probs.get(positive_class, 0.0) >= threshold:
    return positive_class
```

By default we pick the class with the higher score (equivalent to a 0.5
threshold). Raising the threshold favors **precision** (fewer false
positives — fewer ham emails wrongly tagged spam) at the cost of **recall**
(some spam slips through). The plot
`reports/figures/04_metrics_vs_threshold.png` shows this trade-off across
the full range of thresholds.

A practical note: TF-IDF NB tends to produce probabilities that are *less
extreme* than count-based NB. A short, very spammy snippet might still get
P(spam) ≈ 0.1 simply because there are few words to accumulate evidence
from. Lower the threshold (e.g. 0.3) when you want short inputs flagged.

## Computational complexity

- **Fit:** `O(N × L̄ + |V| × |C|)` where `N` is the number of training docs,
  `L̄` is the average tokens per doc, `|V|` is vocab size, `|C|` is the
  number of classes.
- **Predict:** `O(L)` for a document of `L` tokens. Each token is one dict
  lookup.
- **Memory:** `O(|V| × (|C| + 1))` — `|C|` log-prob tables plus one IDF
  table. With our vocab of ~66K and 2 classes, that's about ~200K floats —
  trivially small.

## Why does this work despite the "naive" assumption?

The independence assumption is obviously wrong (in real spam, "free" and
"iPhone" co-occur far more often than chance would suggest). But for
*classification* — picking the winning class — what matters is the *ranking*
of class scores, not their absolute values. Naive Bayes' biased probability
estimates often still rank the correct class on top, so it classifies
correctly even when its probabilities are miscalibrated.
