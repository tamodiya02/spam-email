"""
Generate evaluation plots for the trained TF-IDF Naive Bayes classifier.

Re-loads the dataset, re-splits with the same seed used in train.py, scores
the test set with the saved model, and writes the following figures to
reports/figures/:

  01_data_split.png            Class counts in train vs test
  02_confusion_matrix.png      TP / FP / FN / TN at threshold = 0.5
  03_metrics_bar.png           Accuracy, precision, recall, F1 at threshold = 0.5
  04_metrics_vs_threshold.png  Metrics swept across thresholds 0.01..0.99
  05_roc_curve.png             ROC curve with AUC
  06_score_histogram.png       P(spam) distribution split by true label
"""

import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")  # headless: no display server required
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from classifier import evaluate, train_test_split

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
DATA_PATH = os.path.join(PROJECT_DIR, "data", "processed", "normalized.csv")
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "naive_bayes.pkl")
FIG_DIR = os.path.join(PROJECT_DIR, "reports", "figures")

# Must match train.py.
SEED = 42
TEST_SIZE = 0.2
DEFAULT_THRESHOLD = 0.5


# -------------------- helpers --------------------

def load_dataset(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    return df["text"].astype(str).tolist(), df["label"].tolist()


def score_test_set(model, X_test):
    return np.array([model.predict_proba(t).get(1, 0.0) for t in X_test])


def predictions_from_scores(scores, threshold):
    return (np.asarray(scores) >= threshold).astype(int)


def confusion_counts(y_true, y_pred, positive_class=1):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    pos_t = y_true == positive_class
    pos_p = y_pred == positive_class
    tp = int(np.logical_and(pos_t, pos_p).sum())
    fp = int(np.logical_and(~pos_t, pos_p).sum())
    fn = int(np.logical_and(pos_t, ~pos_p).sum())
    tn = int(np.logical_and(~pos_t, ~pos_p).sum())
    return tp, fp, fn, tn


def metric_curves(y_true, scores, thresholds):
    """Vectorized accuracy/precision/recall/F1 across a list of thresholds."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    accs, precs, recs, f1s = [], [], [], []
    for thr in thresholds:
        y_pred = (scores >= thr).astype(int)
        tp, fp, fn, tn = confusion_counts(y_true, y_pred)
        n = tp + fp + fn + tn
        acc = (tp + tn) / n if n else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        accs.append(acc); precs.append(prec); recs.append(rec); f1s.append(f1)
    return accs, precs, recs, f1s


def roc_points(y_true, scores):
    """Numpy-vectorized ROC curve + AUC via the trapezoidal rule."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    order = np.argsort(-scores)              # high score first
    y_sorted = y_true[order]
    scores_sorted = scores[order]

    P = int((y_true == 1).sum())
    N = len(y_true) - P

    cum_tp = np.cumsum(y_sorted == 1)
    cum_fp = np.cumsum(y_sorted == 0)

    # Mark the last position of each unique score so we only emit one ROC
    # point per threshold value.
    unique_mask = np.concatenate([scores_sorted[:-1] != scores_sorted[1:], [True]])

    tpr = cum_tp[unique_mask] / max(P, 1)
    fpr = cum_fp[unique_mask] / max(N, 1)

    # Anchor at (0, 0) so the curve starts at the origin.
    fpr = np.concatenate([[0.0], fpr])
    tpr = np.concatenate([[0.0], tpr])

    auc = float(np.trapezoid(tpr, fpr)) if len(fpr) >= 2 else 0.0
    return fpr.tolist(), tpr.tolist(), auc


# -------------------- plots --------------------

def plot_data_split(y_train, y_test, out_path):
    train_spam = sum(1 for y in y_train if y == 1)
    train_ham = len(y_train) - train_spam
    test_spam = sum(1 for y in y_test if y == 1)
    test_ham = len(y_test) - test_spam

    labels = ["Train", "Test"]
    ham = [train_ham, test_ham]
    spam = [train_spam, test_spam]
    x = range(len(labels))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x, ham, label="ham (0)", color="#2ca02c")
    ax.bar(x, spam, bottom=ham, label="spam (1)", color="#d62728")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of emails")
    ax.set_title(f"Data split (seed={SEED}, test_size={TEST_SIZE})")
    ax.legend()
    for i, (h, s) in enumerate(zip(ham, spam)):
        total = h + s
        ax.text(i, total + total * 0.01, f"n={total}\n{s}/{total} spam ({s/total:.1%})",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def plot_confusion_matrix(tp, fp, fn, tn, out_path):
    matrix = [[tn, fp], [fn, tp]]
    labels = ["ham (0)", "spam (1)"]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix @ threshold={DEFAULT_THRESHOLD}")
    for i in range(2):
        for j in range(2):
            value = matrix[i][j]
            color = "white" if value > max(map(max, matrix)) / 2 else "black"
            ax.text(j, i, str(value), ha="center", va="center", color=color, fontsize=14)
    fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def plot_metrics_bar(metrics, out_path):
    keys = ["accuracy", "precision", "recall", "f1"]
    values = [metrics[k] for k in keys]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(keys, values, color=colors)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"Test-set metrics @ threshold={DEFAULT_THRESHOLD}")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}",
                ha="center", va="bottom", fontsize=10)
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def plot_metrics_vs_threshold(thresholds, accs, precs, recs, f1s, out_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, accs, label="accuracy", color="#1f77b4")
    ax.plot(thresholds, precs, label="precision", color="#ff7f0e")
    ax.plot(thresholds, recs, label="recall", color="#2ca02c")
    ax.plot(thresholds, f1s, label="F1", color="#d62728")
    ax.axvline(DEFAULT_THRESHOLD, color="gray", linestyle="--", linewidth=1,
               label=f"default ({DEFAULT_THRESHOLD})")
    ax.set_xlabel("Spam threshold (P(spam) cutoff)")
    ax.set_ylabel("Score")
    ax.set_title("Metrics vs. threshold (test set)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def plot_roc(fprs, tprs, auc, out_path):
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(fprs, tprs, color="#1f77b4", label=f"ROC (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve (test set)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


def plot_score_histogram(y_true, scores, out_path):
    spam_scores = [s for s, y in zip(scores, y_true) if y == 1]
    ham_scores = [s for s, y in zip(scores, y_true) if y == 0]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bins = 40
    ax.hist(ham_scores, bins=bins, alpha=0.6, color="#2ca02c",
            label=f"actual ham (n={len(ham_scores)})")
    ax.hist(spam_scores, bins=bins, alpha=0.6, color="#d62728",
            label=f"actual spam (n={len(spam_scores)})")
    ax.axvline(DEFAULT_THRESHOLD, color="black", linestyle="--", linewidth=1,
               label=f"threshold ({DEFAULT_THRESHOLD})")
    ax.set_xlabel("Predicted P(spam)")
    ax.set_ylabel("Count (log scale)")
    ax.set_yscale("log")
    ax.set_title("Predicted-probability histogram by true label")
    ax.legend()
    fig.tight_layout(); fig.savefig(out_path, dpi=130); plt.close(fig)


# -------------------- main --------------------

def main():
    if not os.path.isfile(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}. Run: python3 src/train.py", file=sys.stderr)
        return 1

    print(f"Loading dataset and model...")
    X, y = load_dataset(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, seed=SEED)
    with open(MODEL_PATH, "rb") as fh:
        model = pickle.load(fh)
    print(f"  test set: {len(y_test)} emails  (spam={sum(y_test)}, ham={len(y_test)-sum(y_test)})")

    print("Scoring test set...")
    scores = score_test_set(model, X_test)
    y_pred = predictions_from_scores(scores, DEFAULT_THRESHOLD)
    metrics = evaluate(y_test, y_pred, positive_class=1)
    cm = metrics["confusion_matrix"]
    print(f"  acc={metrics['accuracy']:.4f}  prec={metrics['precision']:.4f}  "
          f"rec={metrics['recall']:.4f}  f1={metrics['f1']:.4f}")

    os.makedirs(FIG_DIR, exist_ok=True)
    print(f"\nWriting figures to {FIG_DIR}/")

    plot_data_split(y_train, y_test, os.path.join(FIG_DIR, "01_data_split.png"))
    print("  01_data_split.png")

    plot_confusion_matrix(cm["TP"], cm["FP"], cm["FN"], cm["TN"],
                          os.path.join(FIG_DIR, "02_confusion_matrix.png"))
    print("  02_confusion_matrix.png")

    plot_metrics_bar(metrics, os.path.join(FIG_DIR, "03_metrics_bar.png"))
    print("  03_metrics_bar.png")

    thresholds = [i / 100 for i in range(1, 100)]
    accs, precs, recs, f1s = metric_curves(y_test, scores, thresholds)
    plot_metrics_vs_threshold(thresholds, accs, precs, recs, f1s,
                              os.path.join(FIG_DIR, "04_metrics_vs_threshold.png"))
    print("  04_metrics_vs_threshold.png")

    fprs, tprs, auc = roc_points(y_test, scores)
    plot_roc(fprs, tprs, auc, os.path.join(FIG_DIR, "05_roc_curve.png"))
    print(f"  05_roc_curve.png  (AUC = {auc:.4f})")

    plot_score_histogram(y_test, scores, os.path.join(FIG_DIR, "06_score_histogram.png"))
    print("  06_score_histogram.png")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
