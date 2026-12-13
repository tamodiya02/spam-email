"""
Spam classifier built from scratch using TF-IDF weighted Multinomial Naive
Bayes with Laplace smoothing.

The algorithm is hand-coded -- no scikit-learn. We do use numpy to store the
per-class log-probability tables and the IDF vector, so fit/predict are
vectorized.

Pipeline at fit time:
  1. Tokenize each training doc (lowercase + alphanumerics+apostrophes).
  2. Build the vocabulary and per-word document frequency (df).
  3. Compute IDF for each word (smoothed: log((N+1)/(df+1)) + 1).
  4. For each doc and class, accumulate TF-IDF "pseudo-counts":
       weight(w, doc) = (1 + log(count)) * idf(w)         # sublinear TF
  5. Compute log-priors P(class) and Laplace-smoothed log-likelihoods
       log P(w | c) = log( (sum of weights for w in class c + alpha) /
                          (total weight in class c + alpha * |V|) )

Pipeline at predict time:
  1. Tokenize the input doc.
  2. Compute its sublinear TF for each token.
  3. For each class, score:
       log_prior[c] + sum_t  tf(t) * idf(t) * log P(t | c)
     restricted to tokens in the training vocabulary (OOV terms are skipped).
  4. Convert log-scores to probabilities via log-sum-exp.
"""

import math
import random
import re
from collections import Counter

import numpy as np


# -------------------- Text preprocessing --------------------

def tokenize(text):
    """Lowercase and split text into word tokens."""
    text = text.lower()
    # Keep alphanumeric characters and apostrophes; everything else is a separator.
    return re.findall(r"[a-z0-9']+", text)


# -------------------- Train/test split --------------------

def train_test_split(X, y, test_size=0.2, seed=42):
    """Shuffle and split data into train and test sets."""
    rng = random.Random(seed)
    indices = list(range(len(X)))
    rng.shuffle(indices)
    split = int(len(X) * (1 - test_size))
    train_idx, test_idx = indices[:split], indices[split:]
    return (
        [X[i] for i in train_idx],
        [X[i] for i in test_idx],
        [y[i] for i in train_idx],
        [y[i] for i in test_idx],
    )


# -------------------- Naive Bayes classifier --------------------

class NaiveBayesSpamClassifier:
    """
    TF-IDF weighted Multinomial Naive Bayes with Laplace (additive) smoothing.

    The math is plain Naive Bayes; numpy is just used to store the dense
    log-probability table (n_classes, vocab_size) and the IDF vector
    (vocab_size,) so scoring is a single matrix-vector multiply.

    Attributes (after fit)
    ----------------------
    classes : list
        Sorted list of class labels (e.g., [0, 1] for ham/spam).
    vocab : list[str]
        Vocabulary in index order; vocab[i] is the word for column i.
    vocab_index : dict[str, int]
        Reverse lookup from word to column index.
    idf : np.ndarray, shape (V,)
        Inverse document frequency per vocabulary word.
    class_log_prior : np.ndarray, shape (C,)
        log P(class) for each class.
    log_prob : np.ndarray, shape (C, V)
        log P(word | class) for each (class, word) pair.

    Hyperparameters
    ---------------
    alpha : float
        Laplace smoothing strength.
    sublinear_tf : bool
        If True, use `1 + log(count)` instead of raw count for term
        frequencies.
    smooth_idf : bool
        If True, IDF is `log((N+1)/(df+1)) + 1`; otherwise `log(N/df)`.
    """

    def __init__(self, alpha=1.0, sublinear_tf=True, smooth_idf=True):
        self.alpha = alpha
        self.sublinear_tf = sublinear_tf
        self.smooth_idf = smooth_idf
        self.classes = []
        self.vocab = []
        self.vocab_index = {}
        self.idf = None
        self.class_log_prior = None
        self.log_prob = None

    # ---- training ----

    def fit(self, X, y):
        """Train on a list of texts X with class labels y."""
        n_docs = len(X)
        self.classes = sorted(set(y))
        n_classes = len(self.classes)
        class_to_idx = {c: i for i, c in enumerate(self.classes)}

        # Pass 1: tokenize once, build vocab + doc frequency.
        all_tokens = [tokenize(t) for t in X]
        df_counter = Counter()
        vocab_set = set()
        for tokens in all_tokens:
            vocab_set.update(tokens)
            for w in set(tokens):
                df_counter[w] += 1

        self.vocab = sorted(vocab_set)
        self.vocab_index = {w: i for i, w in enumerate(self.vocab)}
        V = len(self.vocab)

        df = np.array([df_counter[w] for w in self.vocab], dtype=np.float64)

        # IDF.
        if self.smooth_idf:
            self.idf = np.log((n_docs + 1) / (df + 1)) + 1.0
        else:
            self.idf = np.log(n_docs / df)

        # Pass 2: accumulate per-class TF-IDF pseudo-counts.
        class_word_sum = np.zeros((n_classes, V), dtype=np.float64)
        class_doc_counts = np.zeros(n_classes, dtype=np.int64)

        for tokens, label in zip(all_tokens, y):
            c_idx = class_to_idx[label]
            class_doc_counts[c_idx] += 1

            counts = Counter(tokens)
            n_uniq = len(counts)
            idx_arr = np.fromiter(
                (self.vocab_index[w] for w in counts),
                dtype=np.int64,
                count=n_uniq,
            )
            if self.sublinear_tf:
                tf_arr = np.fromiter(
                    (1.0 + math.log(c) for c in counts.values()),
                    dtype=np.float64,
                    count=n_uniq,
                )
            else:
                tf_arr = np.fromiter(
                    (float(c) for c in counts.values()),
                    dtype=np.float64,
                    count=n_uniq,
                )
            weights = tf_arr * self.idf[idx_arr]
            np.add.at(class_word_sum[c_idx], idx_arr, weights)

        # Class log priors.
        self.class_log_prior = np.log(class_doc_counts / n_docs)

        # log P(w | c) with Laplace smoothing on the TF-IDF totals.
        class_total = class_word_sum.sum(axis=1, keepdims=True)
        denom = class_total + self.alpha * V
        self.log_prob = np.log((class_word_sum + self.alpha) / denom)

    # ---- inference ----

    def _doc_features(self, text):
        """Return (token_indices, tf_values) restricted to in-vocab tokens."""
        counts = Counter(tokenize(text))
        idx, tf = [], []
        for w, c in counts.items():
            i = self.vocab_index.get(w)
            if i is None:
                continue
            idx.append(i)
            tf.append(1.0 + math.log(c) if self.sublinear_tf else float(c))
        return np.asarray(idx, dtype=np.int64), np.asarray(tf, dtype=np.float64)

    def predict_log_scores(self, text):
        """Return a dict {class: unnormalized log-score}."""
        idx, tf = self._doc_features(text)
        if idx.size == 0:
            # All tokens OOV -- score is just the prior.
            return {c: float(self.class_log_prior[i])
                    for i, c in enumerate(self.classes)}

        # weights[k] = tf[k] * idf[idx[k]] -- one per in-vocab token in this doc.
        weights = tf * self.idf[idx]
        # log_prob[:, idx] has shape (C, k); multiplied by weights (k,) gives (C,).
        contrib = self.log_prob[:, idx] @ weights
        scores = self.class_log_prior + contrib
        return {c: float(scores[i]) for i, c in enumerate(self.classes)}

    def predict_proba(self, text):
        """Normalized class probabilities via log-sum-exp."""
        scores = self.predict_log_scores(text)
        score_arr = np.fromiter(scores.values(), dtype=np.float64,
                                count=len(scores))
        max_score = score_arr.max()
        exps = np.exp(score_arr - max_score)
        probs = exps / exps.sum()
        return {c: float(probs[i]) for i, c in enumerate(scores.keys())}

    def explain(self, text, top_k=10, positive_class=1):
        """
        Break the prediction down into per-token contributions.

        Returns a dict with:
          - in_vocab_count / oov_count / oov_sample
          - contributions: list of {word, count, tf, idf, weight, log_p_pos,
            log_p_neg, contribution} where contribution > 0 means the token
            pushes toward `positive_class`.
          - top_pos / top_neg: the top_k tokens pushing each direction.
          - log_prior_pos / log_prior_neg
          - sum_ll_pos / sum_ll_neg (sum of tf*idf*log P(w|c))
          - log_score_pos / log_score_neg (prior + sum_ll)
          - p_pos / p_neg via log-sum-exp
        """
        if len(self.classes) < 2 or positive_class not in self.classes:
            return {}
        pos_idx = self.classes.index(positive_class)
        neg_idx = 1 - pos_idx  # binary case

        counts = Counter(tokenize(text))
        in_vocab_words = []
        oov_words = []
        contributions = []

        for word, c in counts.items():
            i = self.vocab_index.get(word)
            if i is None:
                oov_words.append(word)
                continue
            in_vocab_words.append(word)
            tf = 1.0 + math.log(c) if self.sublinear_tf else float(c)
            idf_i = float(self.idf[i])
            weight = tf * idf_i
            log_p_pos = float(self.log_prob[pos_idx, i])
            log_p_neg = float(self.log_prob[neg_idx, i])
            contribution = weight * (log_p_pos - log_p_neg)
            contributions.append({
                "word": word,
                "count": c,
                "tf": tf,
                "idf": idf_i,
                "weight": weight,
                "log_p_pos": log_p_pos,
                "log_p_neg": log_p_neg,
                "contribution": contribution,
            })

        log_prior_pos = float(self.class_log_prior[pos_idx])
        log_prior_neg = float(self.class_log_prior[neg_idx])
        sum_ll_pos = sum(c["weight"] * c["log_p_pos"] for c in contributions)
        sum_ll_neg = sum(c["weight"] * c["log_p_neg"] for c in contributions)
        log_score_pos = log_prior_pos + sum_ll_pos
        log_score_neg = log_prior_neg + sum_ll_neg

        m = max(log_score_pos, log_score_neg)
        e_pos = math.exp(log_score_pos - m)
        e_neg = math.exp(log_score_neg - m)
        z = e_pos + e_neg
        p_pos = e_pos / z if z else 0.5
        p_neg = e_neg / z if z else 0.5

        top_pos = sorted(contributions, key=lambda x: -x["contribution"])[:top_k]
        top_neg = sorted(contributions, key=lambda x: x["contribution"])[:top_k]

        return {
            "in_vocab_count": len(in_vocab_words),
            "oov_count": len(oov_words),
            "oov_sample": oov_words[:20],
            "contributions": contributions,
            "top_pos": top_pos,
            "top_neg": top_neg,
            "log_prior_pos": log_prior_pos,
            "log_prior_neg": log_prior_neg,
            "sum_ll_pos": sum_ll_pos,
            "sum_ll_neg": sum_ll_neg,
            "log_score_pos": log_score_pos,
            "log_score_neg": log_score_neg,
            "p_pos": p_pos,
            "p_neg": p_neg,
        }

    def top_words(self, top_k=30, positive_class=1):
        """Global most-indicative words for each class, by log P(w|pos)-log P(w|neg)."""
        if len(self.classes) < 2 or positive_class not in self.classes:
            return {"pos": [], "neg": []}
        pos_idx = self.classes.index(positive_class)
        neg_idx = 1 - pos_idx
        diff = self.log_prob[pos_idx] - self.log_prob[neg_idx]
        pos_order = np.argsort(-diff)[:top_k]
        neg_order = np.argsort(diff)[:top_k]
        return {
            "pos": [(self.vocab[i], float(diff[i])) for i in pos_order],
            "neg": [(self.vocab[i], float(diff[i])) for i in neg_order],
        }

    def predict(self, text, threshold=None, positive_class=1):
        """
        Predict the class label for a single text.

        With `threshold` supplied (binary case), it's applied to
        P(positive_class). Higher threshold -> we only call something the
        positive class when very confident, trading recall for precision.
        """
        if threshold is None:
            scores = self.predict_log_scores(text)
            return max(scores, key=scores.get)
        probs = self.predict_proba(text)
        if probs.get(positive_class, 0.0) >= threshold:
            return positive_class
        return next(c for c in self.classes if c != positive_class)


# -------------------- Evaluation metrics --------------------

def evaluate(y_true, y_pred, positive_class=1):
    """Compute accuracy, precision, recall, F1, and the confusion matrix."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    pos_true = y_true == positive_class
    pos_pred = y_pred == positive_class

    tp = int(np.logical_and(pos_true, pos_pred).sum())
    fp = int(np.logical_and(~pos_true, pos_pred).sum())
    fn = int(np.logical_and(pos_true, ~pos_pred).sum())
    tn = int(np.logical_and(~pos_true, ~pos_pred).sum())

    n = tp + fp + fn + tn
    accuracy  = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
    }
