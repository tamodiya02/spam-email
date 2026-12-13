"""
Flask web UI for the trained TF-IDF Naive Bayes spam classifier.

Endpoints:
  GET  /                 -- main page
  GET  /metrics          -- evaluation plots page
  GET  /metrics/<name>   -- individual PNG from reports/figures
  POST /classify         -- classify one text (JSON in, JSON out + explain)
  POST /batch-classify   -- classify many texts (JSON list)
  POST /upload           -- classify uploaded .txt file
  GET  /model-info       -- vocab size, class balance, training metadata
  GET  /top-words        -- global top spam/ham indicative words

Run:
  python3 src/app.py
Then open http://127.0.0.1:5000 in a browser.
"""

import math
import os
import pickle
import sys
import time
from datetime import datetime

from flask import Flask, jsonify, render_template, request, send_from_directory

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "naive_bayes.pkl")
FIGURES_DIR = os.path.join(PROJECT_DIR, "reports", "figures")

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
MODEL_LOADED_AT = time.time()
MODEL_MTIME = os.path.getmtime(MODEL_PATH)

app = Flask(__name__, template_folder="templates", static_folder="static")


# -------------------- helpers --------------------

def _classify_one(text, threshold):
    """Return the full JSON payload for a single text (verdict + explain)."""
    text = (text or "").strip()
    if not text:
        return None
    probs = MODEL.predict_proba(text)
    p_spam = float(probs.get(1, 0.0))
    p_ham = float(probs.get(0, 0.0))
    verdict = "SPAM" if p_spam >= threshold else "HAM"
    explain = MODEL.explain(text, top_k=10, positive_class=1)
    return {
        "verdict": verdict,
        "p_spam": p_spam,
        "p_ham": p_ham,
        "threshold": threshold,
        "explain": explain,
    }


def _clamp_threshold(raw, default=0.5):
    try:
        t = float(raw)
    except (TypeError, ValueError):
        t = default
    return max(0.05, min(0.95, t))


# -------------------- pages --------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/metrics")
def metrics_page():
    if not os.path.isdir(FIGURES_DIR):
        return render_template("metrics.html", plots=[])
    plots = sorted(
        [f for f in os.listdir(FIGURES_DIR) if f.lower().endswith(".png")]
    )
    return render_template("metrics.html", plots=plots)


@app.route("/metrics/<path:name>")
def metrics_image(name):
    return send_from_directory(FIGURES_DIR, name)


# -------------------- JSON endpoints --------------------

@app.route("/classify", methods=["POST"])
def classify():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    threshold = _clamp_threshold(payload.get("threshold", 0.5))

    if not text:
        return jsonify({
            "error": "empty",
            "message": "Paste an email body to classify it.",
        }), 400

    return jsonify(_classify_one(text, threshold))


@app.route("/batch-classify", methods=["POST"])
def batch_classify():
    payload = request.get_json(silent=True) or {}
    texts = payload.get("texts") or []
    threshold = _clamp_threshold(payload.get("threshold", 0.5))

    if not isinstance(texts, list):
        return jsonify({"error": "texts must be a list"}), 400

    results = []
    for t in texts[:500]:  # cap to keep memory sane
        t = (t or "").strip()
        if not t:
            continue
        probs = MODEL.predict_proba(t)
        p_spam = float(probs.get(1, 0.0))
        p_ham = float(probs.get(0, 0.0))
        results.append({
            "text": t if len(t) <= 200 else t[:197] + "...",
            "verdict": "SPAM" if p_spam >= threshold else "HAM",
            "p_spam": p_spam,
            "p_ham": p_ham,
        })
    return jsonify({"threshold": threshold, "results": results})


@app.route("/upload", methods=["POST"])
def upload():
    threshold = _clamp_threshold(request.form.get("threshold", 0.5))
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "no file", "message": "No file was uploaded."}), 400

    filename = f.filename
    if not filename.lower().endswith(".txt"):
        return jsonify({
            "error": "unsupported_type",
            "message": f"Only .txt files are supported (got {filename!r}).",
        }), 400

    raw = f.read()
    if len(raw) > 1_000_000:
        return jsonify({
            "error": "too_large",
            "message": "File exceeds 1 MB. Trim and try again.",
        }), 400
    try:
        text = raw.decode("utf-8", errors="replace")
    except Exception:
        text = raw.decode("latin-1", errors="replace")
    text = text.strip()
    if not text:
        return jsonify({"error": "empty", "message": "The file is empty."}), 400
    return jsonify(_classify_one(text, threshold) | {"filename": filename})


@app.route("/model-info")
def model_info():
    classes = list(MODEL.classes)
    return jsonify({
        "vocab_size": len(MODEL.vocab),
        "classes": classes,
        "class_log_priors": {
            str(c): float(MODEL.class_log_prior[i])
            for i, c in enumerate(classes)
        },
        "class_priors": {
            str(c): float(math.exp(MODEL.class_log_prior[i]))
            for i, c in enumerate(classes)
        },
        "alpha": MODEL.alpha,
        "sublinear_tf": MODEL.sublinear_tf,
        "smooth_idf": MODEL.smooth_idf,
        "model_path": os.path.relpath(MODEL_PATH, PROJECT_DIR),
        "model_size_bytes": os.path.getsize(MODEL_PATH),
        "model_trained_at": datetime.fromtimestamp(MODEL_MTIME).isoformat(timespec="seconds"),
    })


@app.route("/top-words")
def top_words():
    k = request.args.get("k", "30")
    try:
        k = max(1, min(200, int(k)))
    except ValueError:
        k = 30
    tw = MODEL.top_words(top_k=k, positive_class=1)
    return jsonify({
        "spam": [{"word": w, "score": s} for w, s in tw["pos"]],
        "ham": [{"word": w, "score": s} for w, s in tw["neg"]],
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
