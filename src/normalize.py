"""
Merge and normalize the three spam datasets into a single clean CSV.

Inputs (in data/raw/):
  emails.csv             -> columns: text, spam              (spam: 1/0)
  spam.csv               -> columns: Category, Message       (Category: ham/spam)
  spam_ham_dataset.csv   -> columns: , label, text, label_num (label_num: 1/0)

Output:
  data/processed/normalized.csv -> columns: text, label, source
                                   label = 1 (spam) or 0 (ham)
                                   source = which input file the row came from

Cleaning steps (all done with pandas string ops):
  - Strip a leading 'Subject: ' prefix (common in the Enron-style emails).
  - Collapse all whitespace runs to a single space.
  - Trim leading/trailing whitespace.
  - Drop rows whose text is empty after cleaning or whose label is missing.
  - Drop exact duplicates (same cleaned text + same label) across all files.
"""

import os
import sys

import pandas as pd 

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_DIR, "data", "processed")
OUTPUT_PATH = os.path.join(PROCESSED_DIR, "normalized.csv")

LABEL_TEXT_MAP = {"ham": 0, "spam": 1}


def _load_emails_csv():
    """emails.csv: text, spam (1/0)."""
    df = pd.read_csv(os.path.join(RAW_DIR, "emails.csv"))
    return pd.DataFrame({
        "text": df["text"].astype(str),
        "label": pd.to_numeric(df["spam"], errors="coerce"),
        "source": "emails.csv",
    })


def _load_spam_csv():
    """spam.csv: Category (ham/spam), Message. Latin-1 encoded."""
    df = pd.read_csv(os.path.join(RAW_DIR, "spam.csv"), encoding="latin-1")
    return pd.DataFrame({
        "text": df["Message"].astype(str),
        "label": df["Category"].str.strip().str.lower().map(LABEL_TEXT_MAP),
        "source": "spam.csv",
    })


def _load_spam_ham_dataset_csv():
    """spam_ham_dataset.csv: prefer label_num (0/1); fall back to label."""
    df = pd.read_csv(os.path.join(RAW_DIR, "spam_ham_dataset.csv"))
    label_num = pd.to_numeric(df["label_num"], errors="coerce")
    label_text = df["label"].astype(str).str.strip().str.lower().map(LABEL_TEXT_MAP)
    return pd.DataFrame({
        "text": df["text"].astype(str),
        "label": label_num.fillna(label_text),
        "source": "spam_ham_dataset.csv",
    })


SOURCES = [
    ("emails.csv", _load_emails_csv),
    ("spam.csv", _load_spam_csv),
    ("spam_ham_dataset.csv", _load_spam_ham_dataset_csv),
]


def clean_text(series):
    """Strip Subject: prefix, collapse whitespace, trim."""
    return (
        series.str.replace(r"^\s*subject\s*:\s*", "", regex=True, case=False)
              .str.replace(r"\s+", " ", regex=True)
              .str.strip()
    )


def main():
    print("Loading sources...")
    parts = []
    for filename, loader in SOURCES:
        path = os.path.join(RAW_DIR, filename)
        if not os.path.isfile(path):
            print(f"  [skip] {filename}: not found")
            continue
        df = loader()
        df["text"] = clean_text(df["text"])
        df = df.dropna(subset=["label"])
        df = df[df["text"].str.len() > 0]
        df["label"] = df["label"].astype(int)
        print(f"  [ok]   {filename}: {len(df)} usable rows")
        parts.append(df)

    if not parts:
        print("No source files loaded; nothing to write.", file=sys.stderr)
        return 1

    combined = pd.concat(parts, ignore_index=True)
    print(f"\nTotal rows before deduplication: {len(combined)}")

    deduped = combined.drop_duplicates(subset=["text", "label"], keep="first")
    print(f"Total rows after deduplication:  {len(deduped)}")

    spam_count = int((deduped["label"] == 1).sum())
    ham_count = len(deduped) - spam_count
    print(f"  spam (1): {spam_count}")
    print(f"  ham  (0): {ham_count}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    deduped.to_csv(OUTPUT_PATH, index=False)
    print(f"\nWrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
