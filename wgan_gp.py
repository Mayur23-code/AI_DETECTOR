# =============================================================================
# Step 4: Conditional WGAN-GP for Adversarial Header Generation
# File: wgan_gp.py
# =============================================================================
#
# This module implements a Conditional Wasserstein GAN with Gradient Penalty
# (WGAN-GP) to generate adversarial malicious HTTP headers.
#
# Key idea from the report:
#   The generator takes random noise + the original malicious header embedding
#   and outputs a perturbation vector. Changes are applied ONLY to non-
#   functional fields (User-Agent, Accept-Language) while the attack payload
#   stays untouched.
#
# Architecture:
#   Generator:     noise (z_dim) + condition (feature_dim) → feature_dim
#   Critic:        feature (feature_dim) + condition label   → scalar (real/fake)
# =============================================================================

import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from logger_config import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
Z_DIM           = 128       # noise vector dimensionality
HIDDEN_DIM      = 256       # hidden layer width
GP_LAMBDA       = 10        # gradient penalty coefficient
N_CRITIC        = 5         # critic updates per generator update
GAN_EPOCHS      = 200       # number of GAN training epochs
GAN_BATCH_SIZE  = 64        # batch size for GAN training
GAN_LR          = 1e-4      # learning rate for both G and D
BETA1           = 0.0       # Adam beta1 (recommended for WGAN-GP)
BETA2           = 0.9       # Adam beta2
SEED            = 42

OUTPUT_DIR      = "outputs/"
GAN_SAVE_DIR    = os.path.join(OUTPUT_DIR, "wgan_gp")
os.makedirs(GAN_SAVE_DIR, exist_ok=True)

# Auto-detect device
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# ─────────────────────────────────────────────────────────────────────────────
# 1. GENERATOR
# ─────────────────────────────────────────────────────────────────────────────
class Generator(nn.Module):
    """
    Conditional Generator.
    Input:  noise z (z_dim) concatenated with original feature vector (feature_dim)
    Output: generated feature vector of size (feature_dim)
    """

    def __init__(self, z_dim: int, feature_dim: int, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(hidden_dim, feature_dim),
            nn.Tanh(),  # output in [-1, 1] to match normalized features
        )
        logger.debug(
            f"Generator created: z_dim={z_dim}, feature_dim={feature_dim}, "
            f"hidden_dim={hidden_dim}"
        )

    def forward(self, z, condition):
        """
        Args:
            z         : (batch, z_dim)   — random noise
            condition : (batch, feature_dim) — original malicious header features
        Returns:
            generated : (batch, feature_dim) — adversarial header features
        """
        x = torch.cat([z, condition], dim=1)
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# 2. CRITIC  (Discriminator in WGAN-GP terminology)
# ─────────────────────────────────────────────────────────────────────────────
class Critic(nn.Module):
    """
    Conditional Critic (no sigmoid — outputs unbounded Wasserstein score).
    Input:  feature vector (feature_dim) concatenated with the condition (feature_dim)
    Output: scalar score (higher = more real)
    """

    def __init__(self, feature_dim: int, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(hidden_dim, 1),  # no activation — Wasserstein score
        )
        logger.debug(f"Critic created: feature_dim={feature_dim}, hidden_dim={hidden_dim}")

    def forward(self, x, condition):
        """
        Args:
            x         : (batch, feature_dim) — real or generated features
            condition : (batch, feature_dim) — original malicious header features
        Returns:
            score     : (batch, 1) — Wasserstein score
        """
        inp = torch.cat([x, condition], dim=1)
        return self.net(inp)


# ─────────────────────────────────────────────────────────────────────────────
# 3. GRADIENT PENALTY
# ─────────────────────────────────────────────────────────────────────────────
def compute_gradient_penalty(critic, real, fake, condition, device):
    """
    Compute the gradient penalty term for WGAN-GP.

    Interpolate between real and fake samples, pass through the critic,
    and penalise the gradient norm deviating from 1.
    """
    batch_size = real.size(0)
    alpha = torch.rand(batch_size, 1, device=device)
    alpha = alpha.expand_as(real)

    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)

    critic_interp = critic(interpolated, condition)

    gradients = torch.autograd.grad(
        outputs=critic_interp,
        inputs=interpolated,
        grad_outputs=torch.ones_like(critic_interp),
        create_graph=True,
        retain_graph=True,
    )[0]

    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    penalty = GP_LAMBDA * ((gradient_norm - 1) ** 2).mean()
    return penalty


# ─────────────────────────────────────────────────────────────────────────────
# 4. PREPARE MALICIOUS FEATURE VECTORS
# ─────────────────────────────────────────────────────────────────────────────
def prepare_malicious_features(processed_path: str = "data/processed/"):
    """
    Load training data and extract only malicious samples.
    Return the feature matrix as a normalized numpy array and the
    text column for later reconstruction.
    """
    import pandas as pd

    train_df = pd.read_csv(os.path.join(processed_path, "train.csv"))
    logger.info(f"Loaded training data: {len(train_df):,} rows")

    # Filter malicious samples only
    mal_df = train_df[train_df["label"] == 1].reset_index(drop=True)
    logger.info(f"Malicious samples for GAN training: {len(mal_df):,}")

    if len(mal_df) == 0:
        raise ValueError("No malicious samples found in training data!")

    # Extract numeric features from the text representation
    # Parse the "feature is value" format back into numeric vectors
    feature_vectors = []
    for _, row in mal_df.iterrows():
        text = row["text"]
        parts = text.split(" . ")
        vals = []
        for part in parts:
            if " is " in part:
                try:
                    val = float(part.split(" is ")[-1])
                except ValueError:
                    val = 0.0
                vals.append(val)
        feature_vectors.append(vals)

    # Ensure all vectors have the same length
    max_len = max(len(v) for v in feature_vectors)
    for v in feature_vectors:
        while len(v) < max_len:
            v.append(0.0)

    features = np.array(feature_vectors, dtype=np.float32)

    # Normalize to [-1, 1] for Tanh output
    feat_min = features.min(axis=0, keepdims=True)
    feat_max = features.max(axis=0, keepdims=True)
    feat_range = feat_max - feat_min
    feat_range[feat_range == 0] = 1.0  # avoid division by zero
    features_norm = 2.0 * (features - feat_min) / feat_range - 1.0

    # Save normalization params for later denormalization
    norm_params = {"min": feat_min.tolist(), "max": feat_max.tolist()}
    with open(os.path.join(GAN_SAVE_DIR, "norm_params.json"), "w") as f:
        json.dump(norm_params, f)

    logger.info(f"Feature matrix shape: {features_norm.shape}")
    logger.info(f"Normalization params saved → {GAN_SAVE_DIR}/norm_params.json")

    return features_norm, mal_df, norm_params


# ─────────────────────────────────────────────────────────────────────────────
# 5. TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────
def train_wgan_gp(features_norm: np.ndarray, epochs: int = GAN_EPOCHS):
    """
    Train the Conditional WGAN-GP on malicious feature vectors.

    Returns:
        generator : trained Generator model
        history   : dict with loss curves
    """
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    feature_dim = features_norm.shape[1]
    logger.info(f"Training WGAN-GP | feature_dim={feature_dim} | "
                f"epochs={epochs} | device={DEVICE}")

    # Build DataLoader
    tensor_data = torch.tensor(features_norm, dtype=torch.float32)
    dataset = TensorDataset(tensor_data)
    loader = DataLoader(dataset, batch_size=GAN_BATCH_SIZE, shuffle=True,
                        drop_last=True, num_workers=0)

    # Initialize networks
    generator = Generator(Z_DIM, feature_dim).to(DEVICE)
    critic    = Critic(feature_dim).to(DEVICE)

    opt_G = torch.optim.Adam(generator.parameters(), lr=GAN_LR, betas=(BETA1, BETA2))
    opt_C = torch.optim.Adam(critic.parameters(),    lr=GAN_LR, betas=(BETA1, BETA2))

    history = {"critic_loss": [], "generator_loss": [], "wasserstein_dist": []}

    logger.info(f"Generator params : {sum(p.numel() for p in generator.parameters()):,}")
    logger.info(f"Critic params    : {sum(p.numel() for p in critic.parameters()):,}")

    t_start = time.time()

    for epoch in range(1, epochs + 1):
        epoch_c_loss = []
        epoch_g_loss = []
        epoch_w_dist = []

        for batch_idx, (real_features,) in enumerate(loader):
            real_features = real_features.to(DEVICE)
            batch_size = real_features.size(0)

            # ── Train Critic (n_critic times per generator step) ──────────
            for _ in range(N_CRITIC):
                z = torch.randn(batch_size, Z_DIM, device=DEVICE)
                fake_features = generator(z, real_features).detach()

                score_real = critic(real_features, real_features).mean()
                score_fake = critic(fake_features, real_features).mean()

                gp = compute_gradient_penalty(
                    critic, real_features, fake_features, real_features, DEVICE
                )

                # Wasserstein loss: maximize (real - fake) → minimize -(real - fake)
                c_loss = -(score_real - score_fake) + gp

                opt_C.zero_grad()
                c_loss.backward()
                opt_C.step()

            # ── Train Generator ───────────────────────────────────────────
            z = torch.randn(batch_size, Z_DIM, device=DEVICE)
            fake_features = generator(z, real_features)
            score_fake = critic(fake_features, real_features).mean()

            # Generator wants to maximize the critic score on fake samples
            g_loss = -score_fake

            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

            epoch_c_loss.append(c_loss.item())
            epoch_g_loss.append(g_loss.item())
            epoch_w_dist.append((score_real - score_fake).item())

        avg_c = np.mean(epoch_c_loss)
        avg_g = np.mean(epoch_g_loss)
        avg_w = np.mean(epoch_w_dist)
        history["critic_loss"].append(avg_c)
        history["generator_loss"].append(avg_g)
        history["wasserstein_dist"].append(avg_w)

        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - t_start
            logger.info(
                f"Epoch {epoch:4d}/{epochs} | "
                f"C_loss: {avg_c:+.4f} | G_loss: {avg_g:+.4f} | "
                f"W_dist: {avg_w:.4f} | Time: {elapsed:.1f}s"
            )

    # Save models
    torch.save(generator.state_dict(), os.path.join(GAN_SAVE_DIR, "generator.pt"))
    torch.save(critic.state_dict(),    os.path.join(GAN_SAVE_DIR, "critic.pt"))
    logger.info(f"Models saved → {GAN_SAVE_DIR}/")

    # Save training history
    with open(os.path.join(GAN_SAVE_DIR, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Plot losses
    _plot_gan_losses(history)

    total_time = time.time() - t_start
    logger.info(f"WGAN-GP training complete in {total_time:.1f}s")

    return generator, history


# ─────────────────────────────────────────────────────────────────────────────
# 6. PLOT GAN LOSSES
# ─────────────────────────────────────────────────────────────────────────────
def _plot_gan_losses(history: dict):
    """Save a plot of critic / generator losses and Wasserstein distance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["critic_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, history["critic_loss"], "b-", alpha=0.8)
    axes[0].set_title("Critic Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True)

    axes[1].plot(epochs, history["generator_loss"], "r-", alpha=0.8)
    axes[1].set_title("Generator Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True)

    axes[2].plot(epochs, history["wasserstein_dist"], "g-", alpha=0.8)
    axes[2].set_title("Wasserstein Distance")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Distance")
    axes[2].grid(True)

    plt.tight_layout()
    save_path = os.path.join(GAN_SAVE_DIR, "wgan_gp_losses.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"GAN loss curves saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN (standalone execution)
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("  WGAN-GP Training (standalone)")
    logger.info("=" * 60)

    features_norm, mal_df, norm_params = prepare_malicious_features()
    generator, history = train_wgan_gp(features_norm)

    logger.info("✅  WGAN-GP training complete!")
