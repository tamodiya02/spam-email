"""
Flask web UI for the trained TF-IDF Naive Bayes spam classifier.

Loads models/naive_bayes.pkl (produced by train.py) and serves a small
HTML page where you can paste an email body and get a SPAM / HAM verdict
back.

Run:
  python3 src/app.py

Then open http://127.0.0.1:5000 in a browser.
"""

import os
import pickle
import sys

from flask import Flask, jsonify, render_template, request

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "naive_bayes.pkl")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def load_model():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train one first: python3 src/train.py"
        )
    with open(MODEL_PATH, "rb") as fh:
        return pickle.load(fh)


MODEL = load_model()

app = Flask(__name__, template_folder="templates", static_folder="static")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/classify", methods=["POST"])
def classify():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    try:
        threshold = float(payload.get("threshold", 0.5))
    except (TypeError, ValueError):
        threshold = 0.5
    threshold = max(0.05, min(0.95, threshold))

    if not text:
        return jsonify({
            "error": "empty",
            "message": "Paste an email body to classify it.",
        }), 400

    probs = MODEL.predict_proba(text)
    p_spam = float(probs.get(1, 0.0))
    p_ham = float(probs.get(0, 0.0))
    verdict = "SPAM" if p_spam >= threshold else "HAM"

    return jsonify({
        "verdict": verdict,
        "p_spam": p_spam,
        "p_ham": p_ham,
        "threshold": threshold,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
