# =============================================================================
# Step 2: PyTorch Dataset + BERT Model Definition
# File: model.py
# =============================================================================

import torch
from torch.utils.data import Dataset
from transformers import BertForSequenceClassification, BertTokenizer
from logger_config import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
MODEL_NAME  = "bert-base-uncased"   # pre-trained checkpoint to download
MAX_LENGTH  = 128                   # max token length (128 keeps memory low)
NUM_LABELS  = 2                     # binary: benign (0) vs malicious (1)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CUSTOM PYTORCH DATASET
# ─────────────────────────────────────────────────────────────────────────────
class NetworkTrafficDataset(Dataset):
    """
    Wraps a pandas DataFrame with 'text' and 'label' columns.
    Tokenises each text sequence on-the-fly using the BERT tokenizer.
    """

    def __init__(self, dataframe, tokenizer, max_length: int = MAX_LENGTH):
        """
        Args:
            dataframe  : pandas DataFrame with columns ['text', 'label']
            tokenizer  : HuggingFace BertTokenizer instance
            max_length : maximum token length per sequence
        """
        self.texts     = dataframe["text"].tolist()
        self.labels    = dataframe["label"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        """Return the total number of samples."""
        return len(self.texts)

    def __getitem__(self, idx):
        """
        Tokenise a single sample and return a dict of tensors.
        BERT needs three things:
          • input_ids      – token IDs
          • attention_mask – 1 for real tokens, 0 for padding
          • token_type_ids – all zeros for single-sentence classification
        """
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",   # pad short sequences
            truncation=True,        # truncate long sequences
            return_tensors="pt",    # return PyTorch tensors
        )

        return {
            # squeeze(0) removes the batch dimension added by return_tensors='pt'
            "input_ids"      : encoding["input_ids"].squeeze(0),
            "attention_mask" : encoding["attention_mask"].squeeze(0),
            "token_type_ids" : encoding["token_type_ids"].squeeze(0),
            "labels"         : torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ─────────────────────────────────────────────────────────────────────────────
# 2. LOAD TOKENIZER & MODEL
# ─────────────────────────────────────────────────────────────────────────────
def get_tokenizer() -> BertTokenizer:
    """Download (or load from cache) the BERT tokenizer."""
    logger.info(f"Loading tokenizer: {MODEL_NAME}")
    return BertTokenizer.from_pretrained(MODEL_NAME)


def get_model() -> BertForSequenceClassification:
    """
    Load bert-base-uncased and attach a linear classification head.
    BertForSequenceClassification automatically adds:
        BERT encoder → Dropout → Linear(hidden=768, num_labels=2)
    """
    logger.info(f"Loading model: {MODEL_NAME} with {NUM_LABELS} output labels")
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        # Suppress the "some weights not initialised" warning —
        # this is expected because the classification head is new.
        ignore_mismatched_sizes=True,
    )
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters    : {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    return model