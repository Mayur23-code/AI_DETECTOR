# =============================================================================
# Step 6: Attack Success Rate (ASR) Evaluation
# File: evaluate_asr.py
# =============================================================================
#
# Measures the Attack Success Rate (ASR) — the percentage of adversarial
# malicious headers that the BERT classifier misclassifies as benign.
#
# ASR = (# adversarial samples predicted as benign) / (total adversarial samples)
#
# A high ASR means the adversarial samples successfully evade detection.
# =============================================================================

import os
import json
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)
import numpy as np
from logger_config import get_logger
from model import NetworkTrafficDataset, MAX_LENGTH

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
OUTPUT_DIR        = "outputs/"
ADVERSARIAL_CSV   = os.path.join(OUTPUT_DIR, "adversarial_samples.csv")
BATCH_SIZE        = 16

# Auto-detect device
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD BERT MODEL
# ─────────────────────────────────────────────────────────────────────────────
def load_bert_model(model_path: str = "outputs/best_model"):
    """Load a saved BERT classifier and tokenizer."""
    logger.info(f"Loading BERT model from '{model_path}' …")
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path)
    model.to(DEVICE)
    model.eval()
    logger.info("BERT model loaded successfully")
    return tokenizer, model


# ─────────────────────────────────────────────────────────────────────────────
# 2. COMPUTE ASR
# ─────────────────────────────────────────────────────────────────────────────
def compute_asr(
    tokenizer,
    model,
    adv_df: pd.DataFrame,
    label: str = "before",
) -> dict:
    """
    Compute Attack Success Rate on adversarial samples.

    ASR = number of malicious samples predicted as BENIGN (0) / total samples

    Args:
        tokenizer : BERT tokenizer
        model     : BERT classifier
        adv_df    : DataFrame with 'text' and 'label' columns (all label=1)
        label     : 'before' or 'after' (for logging/saving purposes)

    Returns:
        dict with ASR metrics
    """
    logger.info(f"Computing ASR ({label} retraining) on {len(adv_df)} adversarial samples …")

    dataset = NetworkTrafficDataset(adv_df, tokenizer, max_length=MAX_LENGTH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            token_type_ids = batch["token_type_ids"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

            probs = torch.softmax(outputs.logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 0].cpu().numpy())  # prob of benign class

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # ASR: how many malicious samples were misclassified as benign
    total = len(all_preds)
    evaded = (all_preds == 0).sum()  # predicted benign but actually malicious
    detected = (all_preds == 1).sum()  # correctly predicted malicious
    asr = evaded / total * 100

    logger.info(f"")
    logger.info(f"  ┌───── ASR Results ({label} retraining) ─────┐")
    logger.info(f"  │ Total adversarial samples  : {total:>6}       │")
    logger.info(f"  │ Evaded detection (→ benign): {evaded:>6}       │")
    logger.info(f"  │ Correctly detected         : {detected:>6}       │")
    logger.info(f"  │ Attack Success Rate (ASR)  : {asr:>6.2f}%      │")
    logger.info(f"  └──────────────────────────────────────────┘")
    logger.info(f"")

    # Additional metrics
    accuracy  = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="binary", zero_division=0)
    recall    = recall_score(all_labels, all_preds, average="binary", zero_division=0)
    f1        = f1_score(all_labels, all_preds, average="binary", zero_division=0)

    logger.info(f"  Detection accuracy  : {accuracy:.4f}")
    logger.info(f"  Detection precision : {precision:.4f}")
    logger.info(f"  Detection recall    : {recall:.4f}")
    logger.info(f"  Detection F1        : {f1:.4f}")

    results = {
        "label": label,
        "total_samples": int(total),
        "evaded": int(evaded),
        "detected": int(detected),
        "asr_percent": round(asr, 4),
        "detection_accuracy": round(accuracy, 4),
        "detection_precision": round(precision, 4),
        "detection_recall": round(recall, 4),
        "detection_f1": round(f1, 4),
        "avg_benign_prob": round(float(np.mean(all_probs)), 4),
    }

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 3. EVALUATE ON CLEAN TEST SET
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_on_clean_test(
    tokenizer,
    model,
    test_csv: str = "data/processed/test.csv",
    label: str = "before",
) -> dict:
    """
    Evaluate the model on the clean (original) test set.
    Returns standard classification metrics.
    """
    logger.info(f"Evaluating on clean test set ({label} retraining) …")

    test_df = pd.read_csv(test_csv)
    dataset = NetworkTrafficDataset(test_df, tokenizer, max_length=MAX_LENGTH)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            token_type_ids = batch["token_type_ids"].to(DEVICE)
            labels         = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy  = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="binary", zero_division=0)
    recall    = recall_score(all_labels, all_preds, average="binary", zero_division=0)
    f1        = f1_score(all_labels, all_preds, average="binary", zero_division=0)

    logger.info(f"  Clean test accuracy  : {accuracy:.4f}")
    logger.info(f"  Clean test precision : {precision:.4f}")
    logger.info(f"  Clean test recall    : {recall:.4f}")
    logger.info(f"  Clean test F1        : {f1:.4f}")

    report = classification_report(
        all_labels, all_preds,
        target_names=["Benign", "Malicious"],
        output_dict=True,
    )
    logger.debug(f"Classification report:\n{json.dumps(report, indent=2)}")

    return {
        "label": label,
        "clean_test_accuracy": round(accuracy, 4),
        "clean_test_precision": round(precision, 4),
        "clean_test_recall": round(recall, 4),
        "clean_test_f1": round(f1, 4),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 60)
    logger.info("  ASR Evaluation (before retraining)")
    logger.info("=" * 60)

    # Load the baseline BERT model
    tokenizer, model = load_bert_model("outputs/best_model")

    # Load adversarial samples
    if not os.path.exists(ADVERSARIAL_CSV):
        raise FileNotFoundError(
            f"Adversarial samples not found at '{ADVERSARIAL_CSV}'. "
            "Run generate_adversarial.py first."
        )
    adv_df = pd.read_csv(ADVERSARIAL_CSV)
    logger.info(f"Loaded {len(adv_df)} adversarial samples")

    # Compute ASR (before retraining)
    asr_results = compute_asr(tokenizer, model, adv_df, label="before")

    # Evaluate on clean test set
    clean_results = evaluate_on_clean_test(tokenizer, model, label="before")

    # Save results
    all_results = {
        "asr_before": asr_results,
        "clean_test_before": clean_results,
    }
    results_path = os.path.join(OUTPUT_DIR, "asr_before_retraining.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Results saved → {results_path}")

    logger.info("✅  ASR evaluation (before retraining) complete!")
    return all_results


if __name__ == "__main__":
    main()
