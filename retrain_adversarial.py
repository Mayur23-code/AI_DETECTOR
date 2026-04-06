# =============================================================================
# Step 7: Adversarial Retraining + Post-Retraining ASR Comparison
# File: retrain_adversarial.py
# =============================================================================
#
# This script:
#   1. Augments the training set with adversarial samples (keeping label=1)
#   2. Retrains (fine-tunes) BERT using the same hyperparameters as Phase 2
#   3. Evaluates the retrained model on:
#      a. Clean test set (accuracy, precision, recall, F1)
#      b. Adversarial samples (ASR_after)
#   4. Compares ASR_before vs ASR_after
#   5. Generates a final summary table
# =============================================================================

import os
import json
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from model import NetworkTrafficDataset, MAX_LENGTH
from evaluate_asr import compute_asr, evaluate_on_clean_test
from logger_config import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  (matches Phase 2 hyperparameters)
# ─────────────────────────────────────────────────────────────────────────────
PROCESSED_PATH    = "data/processed/"
OUTPUT_DIR        = "outputs/"
ADVERSARIAL_CSV   = os.path.join(OUTPUT_DIR, "adversarial_samples.csv")
RETRAINED_DIR     = os.path.join(OUTPUT_DIR, "retrained_model")
os.makedirs(RETRAINED_DIR, exist_ok=True)

# Same hyperparameters as the original training (Phase 2)
EPOCHS        = 20
BATCH_SIZE    = 16
LEARNING_RATE = 2e-5
WARMUP_RATIO  = 0.1
MAX_GRAD_NORM = 1.0
SEED          = 42

# Auto-detect device
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# ─────────────────────────────────────────────────────────────────────────────
# 1. AUGMENT TRAINING DATA
# ─────────────────────────────────────────────────────────────────────────────
def augment_training_data() -> pd.DataFrame:
    """
    Load the original training data and append adversarial samples.
    Adversarial samples keep their malicious label (1).
    """
    logger.info("Augmenting training data with adversarial samples …")

    train_df = pd.read_csv(os.path.join(PROCESSED_PATH, "train.csv"))
    logger.info(f"  Original training data : {len(train_df):,} rows")
    logger.info(f"    Benign   : {(train_df['label'] == 0).sum():,}")
    logger.info(f"    Malicious: {(train_df['label'] == 1).sum():,}")

    adv_df = pd.read_csv(ADVERSARIAL_CSV)
    logger.info(f"  Adversarial samples    : {len(adv_df):,} rows")

    # Concatenate
    augmented_df = pd.concat([train_df, adv_df], ignore_index=True)
    augmented_df = augmented_df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    logger.info(f"  Augmented training data: {len(augmented_df):,} rows")
    logger.info(f"    Benign   : {(augmented_df['label'] == 0).sum():,}")
    logger.info(f"    Malicious: {(augmented_df['label'] == 1).sum():,}")

    return augmented_df


# ─────────────────────────────────────────────────────────────────────────────
# 2. TRAIN ONE EPOCH
# ─────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, scheduler, epoch: int):
    """Single training epoch with logging."""
    model.train()
    total_loss, all_preds, all_labels = 0.0, [], []

    progress = tqdm(loader, desc=f"  Epoch {epoch} [Retrain]", leave=False)
    for batch in progress:
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        token_type_ids = batch["token_type_ids"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
        )
        loss = outputs.loss
        logits = outputs.logits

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
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


# ─────────────────────────────────────────────────────────────────────────────
# 3. EVALUATE
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model, loader, desc: str = "Val"):
    """Evaluate on a data loader, return metrics."""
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
# 4. ADVERSARIAL RETRAINING
# ─────────────────────────────────────────────────────────────────────────────
def retrain_bert():
    """
    Fine-tune BERT on the augmented training set (original + adversarial).
    Uses the same hyperparameters as the initial training.
    """
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    logger.info("=" * 60)
    logger.info("  ADVERSARIAL RETRAINING (Phase 6)")
    logger.info("=" * 60)

    # ── Load augmented training data ──────────────────────────────────────
    augmented_df = augment_training_data()
    val_df = pd.read_csv(os.path.join(PROCESSED_PATH, "val.csv"))
    test_df = pd.read_csv(os.path.join(PROCESSED_PATH, "test.csv"))

    # ── Load the pre-trained BERT (start from the best baseline model) ────
    logger.info("Loading baseline BERT model for retraining …")
    tokenizer = BertTokenizer.from_pretrained("outputs/best_model")
    model = BertForSequenceClassification.from_pretrained("outputs/best_model")
    model.to(DEVICE)

    # ── Build data loaders ────────────────────────────────────────────────
    train_ds = NetworkTrafficDataset(augmented_df, tokenizer)
    val_ds   = NetworkTrafficDataset(val_df, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

    # ── Optimizer & Scheduler ─────────────────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    logger.info(f"Total training steps: {total_steps}  (warmup: {warmup_steps})")

    # ── Training Loop ─────────────────────────────────────────────────────
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_f1 = 0.0

    logger.info(f"\nStarting adversarial retraining for {EPOCHS} epoch(s) …\n")

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, epoch
        )

        val_loss, val_acc, val_prec, val_rec, val_f1, _, _ = evaluate(
            model, val_loader, desc="Val"
        )

        elapsed = time.time() - t0
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        logger.info(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  "
            f"P: {val_prec:.4f}  R: {val_rec:.4f}  F1: {val_f1:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(RETRAINED_DIR)
            tokenizer.save_pretrained(RETRAINED_DIR)
            logger.info(f"  ✅ New best retrained model saved (val F1 = {best_val_f1:.4f})")

    # ── Save training curves ──────────────────────────────────────────────
    _plot_retrain_curves(history)

    # Save history
    hist_path = os.path.join(RETRAINED_DIR, "retrain_history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Retraining history saved → {hist_path}")

    return tokenizer, model


# ─────────────────────────────────────────────────────────────────────────────
# 5. PLOT RETRAINING CURVES
# ─────────────────────────────────────────────────────────────────────────────
def _plot_retrain_curves(history: dict):
    """Save retrain loss + accuracy curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"],   "r-o", label="Val Loss")
    axes[0].set_title("Adversarial Retrain — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history["train_acc"], "b-o", label="Train Acc")
    axes[1].plot(epochs, history["val_acc"],   "r-o", label="Val Acc")
    axes[1].set_title("Adversarial Retrain — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim([0, 1])
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    save_path = os.path.join(RETRAINED_DIR, "retrain_curves.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Retraining curves saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. COMPARE ASR BEFORE VS AFTER
# ─────────────────────────────────────────────────────────────────────────────
def compare_asr():
    """
    Phase 7 — Evaluate retrained model and compare ASR.

    Loads both models, evaluates on adversarial + clean test set,
    and produces a comparison table.
    """
    logger.info("=" * 60)
    logger.info("  ASR COMPARISON (Phase 7)")
    logger.info("=" * 60)

    adv_df = pd.read_csv(ADVERSARIAL_CSV)

    # ── Load ASR_before results (already computed in evaluate_asr.py) ─────
    before_path = os.path.join(OUTPUT_DIR, "asr_before_retraining.json")
    if os.path.exists(before_path):
        with open(before_path) as f:
            before_results = json.load(f)
        asr_before = before_results["asr_before"]
        clean_before = before_results["clean_test_before"]
    else:
        # Compute on the fly
        logger.info("ASR_before not found — computing now …")
        from evaluate_asr import load_bert_model
        tok_b, model_b = load_bert_model("outputs/best_model")
        asr_before = compute_asr(tok_b, model_b, adv_df, label="before")
        clean_before = evaluate_on_clean_test(tok_b, model_b, label="before")

    # ── Load retrained model and compute ASR_after ────────────────────────
    logger.info("Loading retrained model …")
    tokenizer_a = BertTokenizer.from_pretrained(RETRAINED_DIR)
    model_a = BertForSequenceClassification.from_pretrained(RETRAINED_DIR)
    model_a.to(DEVICE)
    model_a.eval()

    asr_after = compute_asr(tokenizer_a, model_a, adv_df, label="after")
    clean_after = evaluate_on_clean_test(tokenizer_a, model_a, label="after")

    # ── Comparison Table ──────────────────────────────────────────────────
    logger.info("")
    logger.info("╔══════════════════════════════════════════════════════════════╗")
    logger.info("║            FINAL COMPARISON: BEFORE vs AFTER                ║")
    logger.info("╠══════════════════════════════════════════════════════════════╣")
    logger.info(f"║  Metric                  │  Before     │  After      ║")
    logger.info(f"║─────────────────────────-─┼─────────────┼─────────────║")
    logger.info(f"║  ASR (%)                  │  {asr_before['asr_percent']:>8.2f}%  │  {asr_after['asr_percent']:>8.2f}%  ║")
    logger.info(f"║  Adversarial Detection Acc│  {asr_before['detection_accuracy']:>8.4f}   │  {asr_after['detection_accuracy']:>8.4f}   ║")
    logger.info(f"║  Clean Test Accuracy      │  {clean_before['clean_test_accuracy']:>8.4f}   │  {clean_after['clean_test_accuracy']:>8.4f}   ║")
    logger.info(f"║  Clean Test F1            │  {clean_before['clean_test_f1']:>8.4f}   │  {clean_after['clean_test_f1']:>8.4f}   ║")
    logger.info(f"║  Clean Test Precision     │  {clean_before['clean_test_precision']:>8.4f}   │  {clean_after['clean_test_precision']:>8.4f}   ║")
    logger.info(f"║  Clean Test Recall        │  {clean_before['clean_test_recall']:>8.4f}   │  {clean_after['clean_test_recall']:>8.4f}   ║")
    logger.info(f"╚══════════════════════════════════════════════════════════════╝")

    asr_delta = asr_after["asr_percent"] - asr_before["asr_percent"]
    if asr_delta < 0:
        logger.info(f"  📉 ASR decreased by {abs(asr_delta):.2f}% → Model is MORE ROBUST")
    elif asr_delta > 0:
        logger.info(f"  📈 ASR increased by {asr_delta:.2f}% → Model may need more training")
    else:
        logger.info(f"  ─  ASR unchanged")

    # ── Save final comparison ─────────────────────────────────────────────
    comparison = {
        "asr_before": asr_before,
        "asr_after": asr_after,
        "clean_test_before": clean_before,
        "clean_test_after": clean_after,
        "asr_delta_percent": round(asr_delta, 4),
    }
    comp_path = os.path.join(OUTPUT_DIR, "final_comparison.json")
    with open(comp_path, "w") as f:
        json.dump(comparison, f, indent=2)
    logger.info(f"Final comparison saved → {comp_path}")

    # ── Plot comparison bar chart ─────────────────────────────────────────
    _plot_comparison(asr_before, asr_after, clean_before, clean_after)

    return comparison


def _plot_comparison(asr_before, asr_after, clean_before, clean_after):
    """Generate a bar chart comparing before vs after retraining."""
    metrics = ["ASR (%)", "Clean Acc", "Clean F1", "Clean Precision", "Clean Recall"]
    before_vals = [
        asr_before["asr_percent"],
        clean_before["clean_test_accuracy"] * 100,
        clean_before["clean_test_f1"] * 100,
        clean_before["clean_test_precision"] * 100,
        clean_before["clean_test_recall"] * 100,
    ]
    after_vals = [
        asr_after["asr_percent"],
        clean_after["clean_test_accuracy"] * 100,
        clean_after["clean_test_f1"] * 100,
        clean_after["clean_test_precision"] * 100,
        clean_after["clean_test_recall"] * 100,
    ]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width / 2, before_vals, width, label="Before Retraining",
                   color="#FF6B6B", alpha=0.85)
    bars2 = ax.bar(x + width / 2, after_vals, width, label="After Retraining",
                   color="#4ECDC4", alpha=0.85)

    ax.set_ylabel("Percentage (%)")
    ax.set_title("BERT IDS: Before vs After Adversarial Retraining")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f"{height:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f"{height:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "comparison_chart.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Comparison chart saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Phase 6: Retrain
    retrain_bert()

    # Phase 7: Compare
    compare_asr()

    logger.info("✅  Adversarial retraining and comparison complete!")
