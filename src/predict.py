"""
Predict spam vs ham using the trained TF-IDF Naive Bayes model.

Usage:
  echo "Win a free iPhone now!" | python3 src/predict.py
  python3 src/predict.py "Are you free for coffee tomorrow?"
  python3 src/predict.py --threshold 0.3 "limited time offer"
"""

import argparse
import os
import pickle
import sys

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "naive_bayes.pkl")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Classify text as spam or ham.")
    parser.add_argument(
        "text",
        nargs="*",
        help="Text to classify. If omitted, reads one document per line from stdin.",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="P(spam) cutoff for the SPAM label (default: 0.5).",
    )
    parser.add_argument(
        "--model", default=MODEL_PATH,
        help=f"Path to pickled model (default: {MODEL_PATH}).",
    )
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)

    if not os.path.isfile(args.model):
        print(f"Model not found at {args.model}. Run: python3 src/train.py", file=sys.stderr)
        return 1

    with open(args.model, "rb") as fh:
        model = pickle.load(fh)

    if args.text:
        texts = [" ".join(args.text)]
    else:
        texts = [line.rstrip("\n") for line in sys.stdin if line.strip()]

    if not texts:
        print("No input text given.", file=sys.stderr)
        return 1

    for text in texts:
        prob_spam = model.predict_proba(text).get(1, 0.0)
        label = "SPAM" if prob_spam >= args.threshold else "HAM "
        snippet = text if len(text) <= 80 else text[:77] + "..."
        print(f"[{label}  P(spam)={prob_spam:.3f}]  {snippet}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
