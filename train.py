# =============================================================================
# Step 3: Training Script
# File: train.py
# =============================================================================

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")          # headless backend — no display needed
import matplotlib.pyplot as plt
import seaborn as sns

from model import NetworkTrafficDataset, get_tokenizer, get_model

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  (tweak these to your hardware)
# ─────────────────────────────────────────────────────────────────────────────
PROCESSED_PATH = "data/processed/"
OUTPUT_DIR     = "outputs/"
os.makedirs(OUTPUT_DIR, exist_ok=True)

EPOCHS        = 3          # increase to 5 if you have time / GPU
BATCH_SIZE    = 16         # reduce to 8 if you run out of GPU memory
LEARNING_RATE = 2e-5       # standard BERT fine-tuning LR
WARMUP_RATIO  = 0.1        # 10 % of steps used for LR warmup
MAX_GRAD_NORM = 1.0        # gradient clipping threshold
SEED          = 42

# ─────────────────────────────────────────────────────────────────────────────
# MAIN HEADER COLUMNS
# These are the top-level / primary feature columns used when training on
# "headers only" mode.  Adjust this list to match your dataset's column names.
# ─────────────────────────────────────────────────────────────────────────────
MAIN_HEADER_COLUMNS = [
    "text",          # the text column consumed by NetworkTrafficDataset
    "label",         # the target column
    # ↓ add / remove feature column names below as needed
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
    "protocol",
    "packet_length",
    "flow_duration",
]

# Auto-detect GPU / MPS / CPU
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

print(f"[INFO] Using device: {DEVICE}")


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING MODE SELECTION
# ─────────────────────────────────────────────────────────────────────────────
def ask_training_mode() -> str:
    """
    Ask the user interactively which training mode to use.

    Returns
    -------
    "headers" – train only on main header columns
    "full"    – train on the whole preprocessed dataset
    """
    print("\n" + "=" * 60)
    print("  SELECT TRAINING MODE")
    print("=" * 60)
    print("  1. Train only on main headers")
    print("  2. Train on full dataset")
    print("=" * 60)

    while True:
        choice = input("  Enter your choice [1 or 2]: ").strip()
        if choice == "1":
            print("[INFO] Mode selected: headers only\n")
            return "headers"
        elif choice == "2":
            print("[INFO] Mode selected: full dataset\n")
            return "full"
        else:
            print("  Invalid input. Please enter 1 or 2.")


# ─────────────────────────────────────────────────────────────────────────────
# HEADER FILTER
# ─────────────────────────────────────────────────────────────────────────────
def filter_to_main_headers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only the columns listed in MAIN_HEADER_COLUMNS.
    Columns that don't exist in the dataframe are silently skipped so the
    script doesn't crash if a dataset is missing one of the optional columns.
    """
    available = [col for col in MAIN_HEADER_COLUMNS if col in df.columns]
    dropped   = [col for col in MAIN_HEADER_COLUMNS if col not in df.columns]

    if dropped:
        print(f"  [WARN] Header-only mode: these columns were not found and will be skipped: {dropped}")

    print(f"  [INFO] Header-only mode: keeping columns → {available}")
    return df[available].copy()


# ─────────────────────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD SPLITS
# ─────────────────────────────────────────────────────────────────────────────
def load_splits():
    print("[INFO] Loading preprocessed splits …")
    train_df = pd.read_csv(os.path.join(PROCESSED_PATH, "train.csv"))
    val_df   = pd.read_csv(os.path.join(PROCESSED_PATH, "val.csv"))
    test_df  = pd.read_csv(os.path.join(PROCESSED_PATH, "test.csv"))
    print(f"  Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")
    return train_df, val_df, test_df


# ─────────────────────────────────────────────────────────────────────────────
# 2. BUILD DATA LOADERS
# ─────────────────────────────────────────────────────────────────────────────
def build_loaders(train_df, val_df, test_df, tokenizer):
    train_ds = NetworkTrafficDataset(train_df, tokenizer)
    val_ds   = NetworkTrafficDataset(val_df,   tokenizer)
    test_ds  = NetworkTrafficDataset(test_df,  tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# 3. ONE TRAINING EPOCH
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scheduler, epoch: int):
    model.train()
    total_loss, all_preds, all_labels = 0.0, [], []

    progress = tqdm(loader, desc=f"  Epoch {epoch} [Train]", leave=False)
    for batch in progress:
        # Move every tensor in the batch to the target device
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        token_type_ids = batch["token_type_ids"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)

        optimizer.zero_grad()

        # Forward pass — BertForSequenceClassification returns (loss, logits)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
        )
        loss   = outputs.loss
        logits = outputs.logits

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        progress.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    acc      = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


# ─────────────────────────────────────────────────────────────────────────────
# 4. EVALUATION (val or test)
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model, loader, desc: str = "Val"):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"  [{desc}]", leave=False):
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            token_type_ids = batch["token_type_ids"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
            )
            total_loss += outputs.loss.item()
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    avg_loss  = total_loss / len(loader)
    acc       = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="binary", zero_division=0)
    recall    = recall_score(all_labels, all_preds, average="binary", zero_division=0)
    f1        = f1_score(all_labels, all_preds, average="binary", zero_division=0)

    return avg_loss, acc, precision, recall, f1, all_labels, all_preds


# ─────────────────────────────────────────────────────────────────────────────
# 5. PLOT HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def plot_training_curves(history: dict):
    """Save a loss + accuracy curve figure."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Loss
    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"],   "r-o", label="Val Loss")
    axes[0].set_title("Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], "b-o", label="Train Acc")
    axes[1].plot(epochs, history["val_acc"],   "r-o", label="Val Acc")
    axes[1].set_title("Accuracy per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim([0, 1])
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "training_curves.png")
    plt.savefig(save_path)
    plt.close()
    print(f"[INFO] Training curves saved → {save_path}")


def plot_confusion_matrix(y_true, y_pred, title: str = "Confusion Matrix"):
    """Save a labelled confusion-matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign (0)", "Malicious (1)"],
        yticklabels=["Benign (0)", "Malicious (1)"],
    )
    plt.title(title)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(save_path)
    plt.close()
    print(f"[INFO] Confusion matrix saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def main():
    """Entry point for training."""
    set_seed(SEED)

    # ── Training mode selection ────────────────────────────────────────────
    training_mode = ask_training_mode()   # "headers" or "full"

    # ── Load data ──────────────────────────────────────────────────────────
    train_df, val_df, test_df = load_splits()

    # ── Apply header filter if requested ──────────────────────────────────
    if training_mode == "headers":
        print("[INFO] Filtering datasets to main headers only …")
        train_df = filter_to_main_headers(train_df)
        val_df   = filter_to_main_headers(val_df)
        test_df  = filter_to_main_headers(test_df)
        print(f"  Columns retained: {list(train_df.columns)}\n")
    else:
        print(f"[INFO] Using full dataset — {len(train_df.columns)} columns retained.\n")

    # ── Tokenizer & Model ──────────────────────────────────────────────────
    from model import get_tokenizer, get_model
    tokenizer = get_tokenizer()
    model     = get_model()
    model.to(DEVICE)

    # ── Data Loaders ───────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = build_loaders(
        train_df, val_df, test_df, tokenizer
    )

    # ── Optimizer & Scheduler ─────────────────────────────────────────────
    # AdamW is the standard for BERT fine-tuning (adds weight decay)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler    = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(f"[INFO] Total training steps: {total_steps}  (warmup: {warmup_steps})")

    # ── Training ───────────────────────────────────────────────────────────
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_f1   = 0.0
    best_model_path = os.path.join(OUTPUT_DIR, "best_model")

    print(f"\n{'='*60}")
    print(f"  Starting training for {EPOCHS} epoch(s) …")
    print(f"  Training mode : {'Full dataset' if training_mode == 'full' else 'Main headers only'}")
    print(f"{'='*60}\n")

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        # ---- train ----
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, epoch
        )

        # ---- validate ----
        val_loss, val_acc, val_prec, val_rec, val_f1, _, _ = evaluate(
            model, val_loader, desc="Val"
        )

        elapsed = time.time() - t0
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  "
            f"P: {val_prec:.4f}  R: {val_rec:.4f}  F1: {val_f1:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        # Save the best checkpoint based on validation F1
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(best_model_path)
            tokenizer.save_pretrained(best_model_path)
            print(f"  ✅ New best model saved (val F1 = {best_val_f1:.4f})")

    # ── Plot training curves ───────────────────────────────────────────────
    plot_training_curves(history)

    # ── Final evaluation on TEST set ──────────────────────────────────────
    print(f"\n{'='*60}")
    print("  Evaluating best model on TEST set …")
    print(f"{'='*60}\n")

    # Reload the best checkpoint
    from transformers import BertForSequenceClassification, BertTokenizer
    best_tokenizer = BertTokenizer.from_pretrained(best_model_path)
    best_model     = BertForSequenceClassification.from_pretrained(best_model_path)
    best_model.to(DEVICE)

    # Rebuild test loader with best tokenizer (same data, should be identical)
    test_ds     = NetworkTrafficDataset(test_df, best_tokenizer)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    test_loss, test_acc, test_prec, test_rec, test_f1, y_true, y_pred = evaluate(
        best_model, test_loader, desc="Test"
    )

    print("\n── Test Set Results ─────────────────────────────────")
    print(f"  Loss      : {test_loss:.4f}")
    print(f"  Accuracy  : {test_acc:.4f}")
    print(f"  Precision : {test_prec:.4f}")
    print(f"  Recall    : {test_rec:.4f}")
    print(f"  F1-Score  : {test_f1:.4f}")
    print("\n── Classification Report ────────────────────────────")
    print(classification_report(y_true, y_pred, target_names=["Benign", "Malicious"]))

    plot_confusion_matrix(y_true, y_pred)

    # Save metrics to JSON (include training mode for traceability)
    metrics = {
        "training_mode" : training_mode,
        "test_loss"     : round(test_loss,  4),
        "test_accuracy" : round(test_acc,   4),
        "test_precision": round(test_prec,  4),
        "test_recall"   : round(test_rec,   4),
        "test_f1"       : round(test_f1,    4),
    }
    metrics_path = os.path.join(OUTPUT_DIR, "test_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[INFO] Test metrics saved → {metrics_path}")
    print("\n  Training complete!")


if _name_ == "_main_":
    main()
