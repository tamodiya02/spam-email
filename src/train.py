"""
Train the TF-IDF Naive Bayes spam classifier on data/processed/normalized.csv.

Splits 80/20 train/test (seed=42), fits the model, prints metrics + the
top spam- and ham-indicative words, and pickles the trained model to
models/naive_bayes.pkl for use by predict.py / app.py.
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd

from classifier import NaiveBayesSpamClassifier, evaluate, train_test_split

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
DATA_PATH = os.path.join(PROJECT_DIR, "data", "processed", "normalized.csv")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "naive_bayes.pkl")


def load_dataset(path):
    """Read the normalized CSV with pandas; return (texts, labels) lists."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    return df["text"].astype(str).tolist(), df["label"].tolist()


def top_indicative_words(model, target_class, other_class, n=15):
    """
    Words whose log-prob ratio between target_class and other_class is
    largest. Skips very short tokens (1-2 chars).
    """
    ti = model.classes.index(target_class)
    oi = model.classes.index(other_class)
    diffs = model.log_prob[ti] - model.log_prob[oi]

    word_lens = np.fromiter((len(w) for w in model.vocab),
                            dtype=np.int32, count=len(model.vocab))
    masked = np.where(word_lens >= 3, diffs, -np.inf)
    top_idx = np.argsort(-masked)[:n]
    return [(model.vocab[i], float(diffs[i])) for i in top_idx]


def main():
    print(f"Loading {DATA_PATH}")
    X, y = load_dataset(DATA_PATH)
    print(f"  total: {len(X)}   spam: {sum(y)}   ham: {len(y) - sum(y)}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, seed=42)
    print(f"  train: {len(X_train)}   test: {len(X_test)}")

    print("\nFitting TF-IDF Naive Bayes...")
    model = NaiveBayesSpamClassifier(alpha=1.0, sublinear_tf=True, smooth_idf=True)
    model.fit(X_train, y_train)
    print(f"  vocab size: {len(model.vocab)}")

    print("\nEvaluating on held-out test set...")
    y_pred = [model.predict(text) for text in X_test]
    metrics = evaluate(y_test, y_pred, positive_class=1)
    cm = metrics["confusion_matrix"]
    for name in ("accuracy", "precision", "recall", "f1"):
        print(f"  {name:9s}: {metrics[name]:.4f}")
    print(f"  confusion : TP={cm['TP']}  FP={cm['FP']}  FN={cm['FN']}  TN={cm['TN']}")

    print("\nTop spam-indicative words:")
    for word, score in top_indicative_words(model, 1, 0):
        print(f"  {score:+7.3f}  {word}")

    print("\nTop ham-indicative words:")
    for word, score in top_indicative_words(model, 0, 1):
        print(f"  {score:+7.3f}  {word}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(model, fh)
    print(f"\nSaved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
