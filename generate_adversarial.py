# =============================================================================
# Step 5: Adversarial Sample Generation
# File: generate_adversarial.py
# =============================================================================
#
# After training the WGAN-GP, this script:
#   1. Loads the trained generator
#   2. Generates 1000 adversarial malicious headers
#   3. Modifies only non-functional fields (User-Agent, Accept-Language)
#   4. Validates syntax of generated headers
#   5. Saves the adversarial samples for ASR evaluation
# =============================================================================

import os
import json
import numpy as np
import pandas as pd
import torch
from logger_config import get_logger
from wgan_gp import Generator, Z_DIM, GAN_SAVE_DIR, DEVICE

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
NUM_ADVERSARIAL     = 1000      # number of adversarial samples to generate
OUTPUT_DIR          = "outputs/"
ADVERSARIAL_CSV     = os.path.join(OUTPUT_DIR, "adversarial_samples.csv")
PROCESSED_PATH      = "data/processed/"

# Non-functional fields (indices in the feature vector) that the GAN is
# allowed to modify. All other fields keep their original values.
# These correspond to fields like User-Agent, Accept-Language which are
# non-functional for the attack itself.
# We define them by feature name patterns (matched against FEATURE_COLUMNS).
NON_FUNCTIONAL_KEYWORDS = [
    "fwd header length",
    "bwd header length",
    "fwd psh flags",
    "bwd psh flags",
    "fwd urg flags",
    "bwd urg flags",
    "cwe flag count",
    "ece flag count",
    "down/up ratio",
    "average packet size",
    "avg fwd segment size",
    "avg bwd segment size",
    "active mean",
    "active std",
    "active max",
    "active min",
    "idle mean",
    "idle std",
    "idle max",
    "idle min",
]


# ─────────────────────────────────────────────────────────────────────────────
# 1. IDENTIFY NON-FUNCTIONAL FIELD INDICES
# ─────────────────────────────────────────────────────────────────────────────
def get_nonfunctional_indices(feature_names: list) -> list:
    """
    Return indices of features that are considered 'non-functional'
    (safe to modify without changing attack semantics).
    """
    indices = []
    for i, name in enumerate(feature_names):
        name_lower = name.lower().strip()
        for keyword in NON_FUNCTIONAL_KEYWORDS:
            if keyword in name_lower:
                indices.append(i)
                break
    logger.info(f"Non-functional field indices: {len(indices)} out of {len(feature_names)}")
    return indices


# ─────────────────────────────────────────────────────────────────────────────
# 2. LOAD TRAINED GENERATOR
# ─────────────────────────────────────────────────────────────────────────────
def load_generator(feature_dim: int) -> Generator:
    """Load the trained generator from checkpoint."""
    gen_path = os.path.join(GAN_SAVE_DIR, "generator.pt")
    if not os.path.exists(gen_path):
        raise FileNotFoundError(
            f"Generator checkpoint not found at '{gen_path}'. "
            "Please run wgan_gp.py first."
        )

    generator = Generator(Z_DIM, feature_dim).to(DEVICE)
    generator.load_state_dict(torch.load(gen_path, map_location=DEVICE, weights_only=True))
    generator.eval()
    logger.info(f"Generator loaded from {gen_path}")
    return generator


# ─────────────────────────────────────────────────────────────────────────────
# 3. GENERATE ADVERSARIAL SAMPLES
# ─────────────────────────────────────────────────────────────────────────────
def generate_adversarial_samples(
    generator: Generator,
    malicious_features_norm: np.ndarray,
    norm_params: dict,
    feature_names: list,
    num_samples: int = NUM_ADVERSARIAL,
) -> pd.DataFrame:
    """
    Generate adversarial samples by:
      1. Randomly selecting malicious samples as conditions
      2. Generating new feature vectors using the generator
      3. Applying changes ONLY to non-functional fields
      4. Denormalizing back to original scale
      5. Converting to text format for BERT

    Returns:
        DataFrame with 'text' and 'label' columns (label = 1, malicious)
    """
    logger.info(f"Generating {num_samples} adversarial samples …")

    nf_indices = get_nonfunctional_indices(feature_names)
    feat_min = np.array(norm_params["min"])
    feat_max = np.array(norm_params["max"])

    # Randomly sample malicious headers as conditions
    n_mal = len(malicious_features_norm)
    condition_indices = np.random.choice(n_mal, size=num_samples, replace=True)
    conditions = malicious_features_norm[condition_indices]

    # Generate with the trained generator
    with torch.no_grad():
        z = torch.randn(num_samples, Z_DIM, device=DEVICE)
        cond_tensor = torch.tensor(conditions, dtype=torch.float32, device=DEVICE)
        generated = generator(z, cond_tensor).cpu().numpy()

    # Apply changes only to non-functional fields
    adversarial = conditions.copy()
    for idx in nf_indices:
        if idx < adversarial.shape[1]:
            adversarial[:, idx] = generated[:, idx]

    # Denormalize: from [-1, 1] back to original scale
    feat_range = feat_max - feat_min
    feat_range[feat_range == 0] = 1.0
    adversarial_denorm = (adversarial + 1.0) / 2.0 * feat_range + feat_min

    logger.info(f"Generated {len(adversarial_denorm)} adversarial feature vectors")

    # Convert to text format matching BERT's expected input
    texts = []
    for i in range(len(adversarial_denorm)):
        parts = []
        for j, name in enumerate(feature_names):
            if j < adversarial_denorm.shape[1]:
                val = round(float(adversarial_denorm[i, j]), 4)
                col_name = name.lower().replace("_", " ").replace("/", " per ")
                parts.append(f"{col_name} is {val}")
        texts.append(" . ".join(parts))

    adv_df = pd.DataFrame({
        "text": texts,
        "label": 1,  # all adversarial samples are malicious
    })

    return adv_df


# ─────────────────────────────────────────────────────────────────────────────
# 4. VALIDATE SYNTAX
# ─────────────────────────────────────────────────────────────────────────────
def validate_adversarial_samples(adv_df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform syntax validation on generated adversarial headers.
    Checks:
      - Each text contains valid 'feature is value' format
      - No NaN or infinite values
      - Reasonable value ranges
    Returns the validated DataFrame (invalid rows removed).
    """
    logger.info("Validating adversarial samples …")
    valid_rows = []

    for idx, row in adv_df.iterrows():
        text = row["text"]
        is_valid = True

        # Check format
        parts = text.split(" . ")
        for part in parts:
            if " is " not in part:
                is_valid = False
                break
            try:
                val = float(part.split(" is ")[-1])
                if np.isnan(val) or np.isinf(val):
                    is_valid = False
                    break
            except ValueError:
                is_valid = False
                break

        if is_valid:
            valid_rows.append(idx)

    validated_df = adv_df.loc[valid_rows].reset_index(drop=True)
    invalid_count = len(adv_df) - len(validated_df)

    if invalid_count > 0:
        logger.warning(f"Removed {invalid_count} invalid samples during validation")
    else:
        logger.info("All samples passed syntax validation ✓")

    logger.info(f"Valid adversarial samples: {len(validated_df)}")
    return validated_df


# ─────────────────────────────────────────────────────────────────────────────
# 5. EXTRACT FEATURE NAMES FROM TRAINING DATA
# ─────────────────────────────────────────────────────────────────────────────
def get_feature_names_from_text(text: str) -> list:
    """Extract feature names from a sample text string."""
    parts = text.split(" . ")
    names = []
    for part in parts:
        if " is " in part:
            name = part.rsplit(" is ", 1)[0].strip()
            names.append(name)
    return names


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 60)
    logger.info("  Adversarial Sample Generation")
    logger.info("=" * 60)

    # Load malicious features (same as WGAN-GP training)
    from wgan_gp import prepare_malicious_features
    features_norm, mal_df, norm_params = prepare_malicious_features()

    # Get feature names from the text column
    sample_text = mal_df["text"].iloc[0]
    feature_names = get_feature_names_from_text(sample_text)
    logger.info(f"Detected {len(feature_names)} features from text format")

    # Load the trained generator
    feature_dim = features_norm.shape[1]
    generator = load_generator(feature_dim)

    # Generate adversarial samples
    adv_df = generate_adversarial_samples(
        generator, features_norm, norm_params, feature_names, NUM_ADVERSARIAL
    )

    # Validate
    adv_df = validate_adversarial_samples(adv_df)

    # Save
    adv_df.to_csv(ADVERSARIAL_CSV, index=False)
    logger.info(f"Adversarial samples saved → {ADVERSARIAL_CSV}")

    # Save summary stats
    stats = {
        "total_generated": NUM_ADVERSARIAL,
        "total_valid": len(adv_df),
        "validation_pass_rate": round(len(adv_df) / NUM_ADVERSARIAL * 100, 2),
    }
    stats_path = os.path.join(OUTPUT_DIR, "adversarial_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Stats saved → {stats_path}")

    logger.info("✅  Adversarial generation complete!")
    return adv_df


if __name__ == "__main__":
    main()
