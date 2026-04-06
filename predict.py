# =============================================================================
# Step 4: Inference — Sample Predictions
# File: predict.py
# =============================================================================

import os
import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from model import NetworkTrafficDataset, MAX_LENGTH
from torch.utils.data import DataLoader
from logger_config import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH     = "outputs/best_model"     # saved by train.py
TEST_CSV       = "data/processed/test.csv"
NUM_SAMPLES    = 20                        # how many rows to show
BATCH_SIZE     = 8

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

LABEL_MAP = {0: "BENIGN", 1: "MALICIOUS"}


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────
def load_model_and_tokenizer():
    logger.info(f"Loading model from '{MODEL_PATH}' …")
    tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
    model     = BertForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


# ─────────────────────────────────────────────────────────────────────────────
# PREDICT ON A DATAFRAME
# ─────────────────────────────────────────────────────────────────────────────
def predict(df: pd.DataFrame, tokenizer, model) -> pd.DataFrame:
    """Run inference and return df with 'predicted' and 'confidence' columns."""
    dataset = NetworkTrafficDataset(df, tokenizer, max_length=MAX_LENGTH)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    all_preds, all_confs = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            token_type_ids = batch["token_type_ids"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            # Convert logits → probabilities using softmax
            probs = torch.softmax(outputs.logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            # Confidence = probability of the predicted class
            all_confs.extend(
                probs[range(len(preds)), preds].cpu().numpy()
            )

    df = df.copy()
    df["predicted"]       = all_preds
    df["predicted_label"] = df["predicted"].map(LABEL_MAP)
    df["confidence"]      = [round(float(c), 4) for c in all_confs]
    df["true_label"]      = df["label"].map(LABEL_MAP)
    df["correct"]         = df["predicted"] == df["label"]
    return df


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Load the saved model
    tokenizer, model = load_model_and_tokenizer()

    # 2. Load test set and take a random sample
    test_df  = pd.read_csv(TEST_CSV)
    sample   = test_df.sample(n=min(NUM_SAMPLES, len(test_df)), random_state=42).reset_index(drop=True)

    # 3. Run predictions
    results = predict(sample, tokenizer, model)

    # 4. Display
    display_cols = ["true_label", "predicted_label", "confidence", "correct"]
    print("\n" + "=" * 65)
    print(f"  Sample Predictions (first {NUM_SAMPLES} rows)")
    print("=" * 65)
    print(results[display_cols].to_string(index=True))

    correct_count = results["correct"].sum()
    logger.info(f"Accuracy on this sample: {correct_count}/{len(results)} = "
          f"{correct_count / len(results) * 100:.1f}%")

    # 5. Optionally save to CSV
    out_path = "outputs/sample_predictions.csv"
    results[display_cols].to_csv(out_path, index=False)
    logger.info(f"Predictions saved → {out_path}")