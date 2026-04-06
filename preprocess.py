# =============================================================================
# Step 1: Data Preprocessing for CICIDS2017 Dataset
# File: preprocess.py
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os
import json

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — edit these paths before running
# ─────────────────────────────────────────────────────────────────────────────
RAW_DATA_PATH  = "data/raw/"          # folder containing your CSV files
PROCESSED_PATH = "data/processed/"    # where cleaned splits will be saved
os.makedirs(PROCESSED_PATH, exist_ok=True)

# CICIDS2017 comes as multiple CSVs (one per day). We load them all.
# If you have a single merged file just set SINGLE_FILE = True and update path.
SINGLE_FILE      = False
SINGLE_FILE_PATH = "data/raw/network_traffic.csv"

# How many rows to sample for quick testing (set None to use full dataset)
# Recommended: start with 50_000, then scale up once everything works.
SAMPLE_SIZE = 50_000


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: which columns are numeric features we want to describe as text
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_COLUMNS = [
    " Flow Duration",
    " Total Fwd Packets",
    " Total Backward Packets",
    "Total Length of Fwd Packets",
    " Total Length of Bwd Packets",
    " Fwd Packet Length Max",
    " Fwd Packet Length Min",
    " Fwd Packet Length Mean",
    " Bwd Packet Length Max",
    " Bwd Packet Length Min",
    " Bwd Packet Length Mean",
    " Flow Bytes/s",
    " Flow Packets/s",
    " Flow IAT Mean",
    " Flow IAT Std",
    " Fwd IAT Mean",
    " Bwd IAT Mean",
    " Fwd PSH Flags",
    " Bwd PSH Flags",
    " Fwd URG Flags",
    " Bwd URG Flags",
    " Fwd Header Length",
    " Bwd Header Length",
    " Fwd Packets/s",
    " Bwd Packets/s",
    " Min Packet Length",
    " Max Packet Length",
    " Packet Length Mean",
    " Packet Length Std",
    " Packet Length Variance",
    " FIN Flag Count",
    " SYN Flag Count",
    " RST Flag Count",
    " PSH Flag Count",
    " ACK Flag Count",
    " URG Flag Count",
    " CWE Flag Count",
    " ECE Flag Count",
    " Down/Up Ratio",
    " Average Packet Size",
    " Avg Fwd Segment Size",
    " Avg Bwd Segment Size",
    "Active Mean",
    " Active Std",
    " Active Max",
    " Active Min",
    "Idle Mean",
    " Idle Std",
    " Idle Max",
    " Idle Min",
]

LABEL_COLUMN = " Label"   # column name in CICIDS2017 CSVs


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    """Load one or more CSV files and return a single DataFrame."""
    if SINGLE_FILE:
        print(f"[INFO] Loading single file: {SINGLE_FILE_PATH}")
        df = pd.read_csv(SINGLE_FILE_PATH, low_memory=False)
    else:
        csv_files = [
            os.path.join(RAW_DATA_PATH, f)
            for f in os.listdir(RAW_DATA_PATH)
            if f.endswith(".csv")
        ]
        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files found in '{RAW_DATA_PATH}'. "
                "Please place your CICIDS2017 CSVs there."
            )
        print(f"[INFO] Found {len(csv_files)} CSV file(s). Loading …")
        frames = []
        for path in csv_files:
            print(f"       → {path}")
            frames.append(pd.read_csv(path, low_memory=False))
        df = pd.concat(frames, ignore_index=True)

    print(f"[INFO] Loaded {len(df):,} rows × {len(df.columns)} columns")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. CLEAN DATA
# ─────────────────────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle nulls, infinities, and duplicate rows."""

    print("\n[STEP 2] Cleaning data …")

    # 2a. Strip whitespace from column names (CICIDS2017 has leading spaces)
    df.columns = df.columns.str.strip()
    # Also strip the label column reference
    global LABEL_COLUMN, FEATURE_COLUMNS
    LABEL_COLUMN = LABEL_COLUMN.strip()
    FEATURE_COLUMNS = [c.strip() for c in FEATURE_COLUMNS]

    print(f"  Columns after strip: {list(df.columns[:5])} …")

    # 2b. Drop duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    print(f"  Dropped {before - len(df):,} duplicate rows")

    # 2c. Replace ±Inf with NaN then fill NaN with column median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    null_counts = df[numeric_cols].isnull().sum().sum()
    print(f"  Null / Inf values found: {null_counts:,}  → filling with median")
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    print(f"  Remaining rows after cleaning: {len(df):,}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. ENCODE LABELS  (binary: 0 = BENIGN, 1 = MALICIOUS)
# ─────────────────────────────────────────────────────────────────────────────
def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Map every label to 0 (benign) or 1 (malicious)."""

    print("\n[STEP 3] Encoding labels …")
    print(f"  Unique raw labels: {df[LABEL_COLUMN].unique()}")

    # CICIDS2017 uses 'BENIGN' for normal traffic; everything else is an attack
    df["label"] = (df[LABEL_COLUMN].str.strip().str.upper() != "BENIGN").astype(int)

    benign_count    = (df["label"] == 0).sum()
    malicious_count = (df["label"] == 1).sum()
    print(f"  Benign samples   : {benign_count:,}")
    print(f"  Malicious samples: {malicious_count:,}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. CONVERT FEATURES → TEXT  (so BERT can read them)
# ─────────────────────────────────────────────────────────────────────────────
def features_to_text(row: pd.Series, feature_cols: list) -> str:
    """
    Convert a row of numeric network features into a natural-language-style
    sentence that BERT can tokenise.

    Example output:
      "flow duration is 123456 . total fwd packets is 10 . ..."
    """
    parts = []
    for col in feature_cols:
        if col in row.index:
            value = row[col]
            # Round floats to 4 decimal places to keep sequences short
            if isinstance(value, float):
                value = round(value, 4)
            # Replace underscores/slashes with spaces for readability
            col_name = col.lower().replace("_", " ").replace("/", " per ")
            parts.append(f"{col_name} is {value}")
    return " . ".join(parts)


def build_text_column(df: pd.DataFrame) -> pd.DataFrame:
    """Apply features_to_text to every row → new column 'text'."""

    print("\n[STEP 4] Building text sequences for BERT …")

    # Keep only columns that actually exist in the DataFrame
    available = [c for c in FEATURE_COLUMNS if c in df.columns]
    missing   = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        print(f"  [WARN] {len(missing)} feature column(s) not found — skipping them.")
        print(f"         First few missing: {missing[:5]}")

    df["text"] = df[available].apply(
        lambda row: features_to_text(row, available), axis=1
    )
    print(f"  Sample text (first row):\n  {df['text'].iloc[0][:200]} …")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5. SAMPLE (optional, for faster experimentation)
# ─────────────────────────────────────────────────────────────────────────────
def maybe_sample(df: pd.DataFrame) -> pd.DataFrame:
    if SAMPLE_SIZE is not None and len(df) > SAMPLE_SIZE:
        print(f"\n[STEP 5] Sampling {SAMPLE_SIZE:,} rows (stratified) …")
        df, _ = train_test_split(
            df, train_size=SAMPLE_SIZE, stratify=df["label"], random_state=42
        )
        df = df.reset_index(drop=True)
    else:
        print(f"\n[STEP 5] Using full dataset ({len(df):,} rows)")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 6. SPLIT  (70 / 15 / 15)
# ─────────────────────────────────────────────────────────────────────────────
def split_data(df: pd.DataFrame):
    """Stratified 70 / 15 / 15 split."""

    print("\n[STEP 6] Splitting into train / val / test …")

    train_df, temp_df = train_test_split(
        df[["text", "label"]],
        test_size=0.30,
        stratify=df["label"],
        random_state=42,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=42,
    )

    print(f"  Train : {len(train_df):,} rows")
    print(f"  Val   : {len(val_df):,}   rows")
    print(f"  Test  : {len(test_df):,}   rows")
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 7. SAVE
# ─────────────────────────────────────────────────────────────────────────────
def save_splits(train_df, val_df, test_df):
    train_df.to_csv(os.path.join(PROCESSED_PATH, "train.csv"), index=False)
    val_df.to_csv(  os.path.join(PROCESSED_PATH, "val.csv"),   index=False)
    test_df.to_csv( os.path.join(PROCESSED_PATH, "test.csv"),  index=False)
    print(f"\n[INFO] Splits saved to '{PROCESSED_PATH}'")

    # Save a small stats file for reference
    stats = {
        "train_size"     : len(train_df),
        "val_size"       : len(val_df),
        "test_size"      : len(test_df),
        "train_benign"   : int((train_df["label"] == 0).sum()),
        "train_malicious": int((train_df["label"] == 1).sum()),
    }
    with open(os.path.join(PROCESSED_PATH, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print("[INFO] Dataset stats saved to 'data/processed/stats.json'")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  CICIDS2017 → BERT Preprocessing Pipeline")
    print("=" * 60)

    df = load_data()
    df = clean_data(df)
    df = encode_labels(df)
    df = build_text_column(df)
    df = maybe_sample(df)
    train_df, val_df, test_df = split_data(df)
    save_splits(train_df, val_df, test_df)

    print("\n✅  Preprocessing complete! Next → run  train.py")