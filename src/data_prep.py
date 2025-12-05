import os
import re
import sys
import argparse
from typing import List, Optional

import numpy as np
import pandas as pd

# Handle relative imports
try:
    from .utils import ensure_dirs, DATA_DIR
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from src.utils import ensure_dirs, DATA_DIR

LABELS = ["Polite", "Rude", "Neutral", "Sarcastic"]


def _read_csv_with_fallback(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # If no header, try to set
    if df.columns.tolist() == [0] or len(df.columns) == 1 and df.columns[0] not in ["text", "label"]:
        df.columns = ["text"]
    # If label missing, infer from filename
    if "label" not in df.columns:
        label = os.path.splitext(os.path.basename(path))[0].capitalize()
        df["label"] = label
    return df[["text", "label"]]


def load_and_combine(csv_paths: List[Optional[str]]) -> pd.DataFrame:
    """
    Load and combine multiple CSVs containing chat messages with labels.

    Each CSV should have columns 'text' and 'label'. If 'label' is missing,
    it's inferred from filename (polite/rude/neutral/sarcastic). Skips None paths.

    Returns a shuffled DataFrame and saves to data/attitude_dataset_1000.csv
    """
    ensure_dirs()
    frames = []
    for path in csv_paths:
        if path is None:
            continue
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing file: {path}. Place files in 'data/' folder.")
        df = _read_csv_with_fallback(path)
        # Validate labels
        invalid = df[~df["label"].isin(LABELS)]
        if not invalid.empty:
            raise ValueError(f"Found invalid labels in {path}: {invalid['label'].unique().tolist()}")
        frames.append(df)
    if not frames:
        raise ValueError("No valid CSV paths provided.")
    combined = pd.concat(frames, ignore_index=True)
    combined["text"] = combined["text"].astype(str).map(clean_text)
    combined = combined.sample(frac=1.0, random_state=42).reset_index(drop=True)
    save_path = os.path.join(DATA_DIR, "attitude_dataset_1000.csv")
    save_combined(combined, save_path)
    return combined


def clean_text(text: str) -> str:
    """Basic normalization: lowercase, strip, collapse spaces; keep punctuation."""
    text = text.lower().strip()
    # Replace multiple spaces with single space
    text = re.sub(r"\s+", " ", text)
    return text


def _emoji_pattern():
    # Basic emoji unicode ranges
    return re.compile(r"[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]")


def elongated_word_count(text: str) -> int:
    # Count words with repeated characters (e.g., coooool)
    return len(re.findall(r"\b\w*(\w)\1{2,}\w*\b", text))


def generate_engineered_features(series: pd.Series) -> np.ndarray:
    """
    Generate numeric features from text series.

    Returns array with columns: [punct_count, caps_ratio, emoji_count, elongated_count, word_count]
    """
    emojire = _emoji_pattern()
    feats = []
    for t in series.astype(str):
        punct = sum(ch in "!?.,;:" for ch in t)
        caps = sum(ch.isupper() for ch in t)
        letters = sum(ch.isalpha() for ch in t)
        caps_ratio = (caps / letters) if letters > 0 else 0.0
        emoji_cnt = len(emojire.findall(t))
        elong_cnt = elongated_word_count(t)
        word_cnt = len(t.split())
        feats.append([punct, caps_ratio, emoji_cnt, elong_cnt, word_cnt])
    return np.array(feats, dtype=float)


def save_combined(df: pd.DataFrame, path: str = os.path.join(DATA_DIR, "attitude_dataset_1000.csv")) -> None:
    """Save combined dataset to path with headers text,label."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine CSVs into single dataset.")
    parser.add_argument("--combine", action="store_true", help="Combine default data/*.csv into dataset")
    args = parser.parse_args()
    if args.combine:
        paths = [
            os.path.join(DATA_DIR, "polite.csv"),
            os.path.join(DATA_DIR, "rude.csv"),
            os.path.join(DATA_DIR, "neutral.csv"),
            os.path.join(DATA_DIR, "sarcastic.csv"),
        ]
        df = load_and_combine(paths)
        print(f"Combined dataset saved. Rows: {len(df)}")
