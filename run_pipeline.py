# =============================================================================
# Master Pipeline — Runs All Phases End-to-End
# File: run_pipeline.py
# =============================================================================
#
# This is the single entry point that orchestrates the entire project:
#
#   Phase 1: Data Preprocessing         (preprocess.py)
#   Phase 2: BERT Classifier Training   (train.py)
#   Phase 3: WGAN-GP Training           (wgan_gp.py)
#   Phase 4: Adversarial Generation     (generate_adversarial.py)
#   Phase 5: ASR Evaluation (before)    (evaluate_asr.py)
#   Phase 6: Adversarial Retraining     (retrain_adversarial.py)
#   Phase 7: ASR Comparison (after)     (retrain_adversarial.py → compare_asr)
#   Phase 8: Final Summary              (this file)
#
# Usage:
#   python run_pipeline.py                          # run all phases (full dataset)
#   python run_pipeline.py --mode headers           # train on main headers only
#   python run_pipeline.py --mode full              # train on whole dataset (explicit)
#   python run_pipeline.py --skip-to 3             # skip to Phase 3 (assumes 1-2 done)
#   python run_pipeline.py --skip-to 2 --mode headers  # resume from Phase 2, headers mode
# =============================================================================

import os
import sys
import json
import time
import argparse
from datetime import datetime
from logger_config import get_logger

logger = get_logger("pipeline")


def phase_1():
    """Phase 1: Data Preprocessing."""
    logger.info("=" * 70)
    logger.info("  PHASE 1: Data Preprocessing (preprocess.py)")
    logger.info("=" * 70)

    from preprocess import (
        load_data, clean_data, encode_labels,
        build_text_column, maybe_sample, split_data, save_splits,
    )

    df = load_data()
    df = clean_data(df)
    df = encode_labels(df)
    df = build_text_column(df)
    df = maybe_sample(df)
    train_df, val_df, test_df = split_data(df)
    save_splits(train_df, val_df, test_df)

    logger.info("  Phase 1 complete — preprocessed data saved to data/processed/\n")


def phase_2():
    """Phase 2: BERT Classifier Training."""
    logger.info("=" * 70)
    logger.info("  PHASE 2: BERT Classifier Training (train.py)")
    logger.info("=" * 70)

    from train import main as train_main
    train_main()   # will prompt the user to choose headers or full

    logger.info("  Phase 2 complete — BERT model saved to outputs/best_model/\n")


def phase_3():
    """Phase 3: WGAN-GP Training."""
    logger.info("=" * 70)
    logger.info("  PHASE 3: WGAN-GP Training (wgan_gp.py)")
    logger.info("=" * 70)

    from wgan_gp import prepare_malicious_features, train_wgan_gp
    features_norm, mal_df, norm_params = prepare_malicious_features()
    generator, history = train_wgan_gp(features_norm)

    logger.info("  Phase 3 complete — WGAN-GP saved to outputs/wgan_gp/\n")


def phase_4():
    """Phase 4: Adversarial Sample Generation."""
    logger.info("=" * 70)
    logger.info("  PHASE 4: Adversarial Sample Generation")
    logger.info("=" * 70)

    from generate_adversarial import main as gen_main
    gen_main()

    logger.info("  Phase 4 complete — 1000 adversarial samples generated\n")


def phase_5():
    """Phase 5: ASR Evaluation (before retraining)."""
    logger.info("=" * 70)
    logger.info("  PHASE 5: ASR Evaluation (before retraining)")
    logger.info("=" * 70)

    from evaluate_asr import main as asr_main
    asr_main()

    logger.info("  Phase 5 complete — ASR (before) measured\n")


def phase_6():
    """Phase 6: Adversarial Retraining."""
    logger.info("=" * 70)
    logger.info("  PHASE 6: Adversarial Retraining")
    logger.info("=" * 70)

    from retrain_adversarial import retrain_bert
    retrain_bert()

    logger.info("  Phase 6 complete — BERT retrained with adversarial data\n")


def phase_7():
    """Phase 7: ASR Comparison (after retraining)."""
    logger.info("=" * 70)
    logger.info("  PHASE 7: ASR Comparison")
    logger.info("=" * 70)

    from retrain_adversarial import compare_asr
    comparison = compare_asr()

    logger.info("  Phase 7 complete — ASR comparison generated\n")
    return comparison


def phase_8(comparison: dict = None):
    """Phase 8: Final Summary and Documentation."""
    logger.info("=" * 70)
    logger.info("  PHASE 8: Final Summary")
    logger.info("=" * 70)

    output_dir = "outputs/"

    # Load comparison results if not passed
    if comparison is None:
        comp_path = os.path.join(output_dir, "final_comparison.json")
        if os.path.exists(comp_path):
            with open(comp_path) as f:
                comparison = json.load(f)
        else:
            logger.warning("No comparison results found — skipping summary table")
            return

    # Print final summary table
    logger.info("")
    logger.info("╔══════════════════════════════════════════════════════════════════════╗")
    logger.info("║                     FINAL RESULTS SUMMARY                           ║")
    logger.info("╠══════════════════════════════════════════════════════════════════════╣")
    logger.info("║                                                                      ║")
    logger.info("║  Model Version          │  Metric         │  Value                   ║")
    logger.info("║─────────────────────────┼─────────────────┼──────────────────────────║")

    ab = comparison.get("asr_before", {})
    aa = comparison.get("asr_after", {})
    cb = comparison.get("clean_test_before", {})
    ca = comparison.get("clean_test_after", {})

    logger.info(f"║  Original BERT          │  Clean Acc      │  {cb.get('clean_test_accuracy', 'N/A')}      ║")
    logger.info(f"║  Original BERT          │  Clean F1       │  {cb.get('clean_test_f1', 'N/A')}      ║")
    logger.info(f"║  Original BERT          │  Clean Precision│  {cb.get('clean_test_precision', 'N/A')}      ║")
    logger.info(f"║  Original BERT          │  Clean Recall   │  {cb.get('clean_test_recall', 'N/A')}      ║")
    logger.info(f"║  Original BERT          │  ASR            │  {ab.get('asr_percent', 'N/A')}%     ║")
    logger.info(f"║─────────────────────────┼─────────────────┼──────────────────────────║")
    logger.info(f"║  Adversarially Trained  │  Clean Acc      │  {ca.get('clean_test_accuracy', 'N/A')}      ║")
    logger.info(f"║  Adversarially Trained  │  Clean F1       │  {ca.get('clean_test_f1', 'N/A')}      ║")
    logger.info(f"║  Adversarially Trained  │  Clean Precision│  {ca.get('clean_test_precision', 'N/A')}      ║")
    logger.info(f"║  Adversarially Trained  │  Clean Recall   │  {ca.get('clean_test_recall', 'N/A')}      ║")
    logger.info(f"║  Adversarially Trained  │  ASR            │  {aa.get('asr_percent', 'N/A')}%     ║")
    logger.info(f"║─────────────────────────┼─────────────────┼──────────────────────────║")
    logger.info(f"║  ASR Delta              │                 │  {comparison.get('asr_delta_percent', 'N/A')}%     ║")
    logger.info("║                                                                      ║")
    logger.info("╚══════════════════════════════════════════════════════════════════════╝")

    # List all output artifacts
    logger.info("\n   Output Artifacts:")
    for root, dirs, files in os.walk(output_dir):
        for f in sorted(files):
            fpath = os.path.join(root, f)
            size = os.path.getsize(fpath)
            logger.info(f"    {fpath} ({size:,} bytes)")

    logger.info("\n  All 8 phases complete! Pipeline finished successfully.")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="BERT IDS + WGAN-GP Adversarial Training Pipeline",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--skip-to", type=int, default=1, choices=range(1, 9),
        help="Skip to a specific phase (1-8). Previous phases must be complete.",
    )
    args = parser.parse_args()

    start_phase = args.skip_to

    logger.info("=" * 70)
    logger.info("  BERT IDS + WGAN-GP Adversarial Training Pipeline")
    logger.info(f"  Started at    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"  Starting from : Phase {start_phase}")
    logger.info("=" * 70)

    pipeline_start = time.time()

    comparison = None
    for phase_num in range(start_phase, 9):
        t0 = time.time()
        logger.info(f"\n{'─' * 70}")
        logger.info(f"  ▶ Starting Phase {phase_num} …")
        logger.info(f"{'─' * 70}\n")

        if phase_num == 8:
            result = phase_8(comparison)
        else:
            phases = {1: phase_1, 2: phase_2, 3: phase_3, 4: phase_4,
                      5: phase_5, 6: phase_6, 7: phase_7}
            result = phases[phase_num]()

        if phase_num == 7:
            comparison = result

        elapsed = time.time() - t0
        logger.info(f"  Phase {phase_num} took {elapsed:.1f}s")

    total_time = time.time() - pipeline_start
    logger.info(f"\n{'═' * 70}")
    logger.info(f"  Total pipeline time: {total_time:.1f}s")
    logger.info(f"  Log file: {os.path.abspath('logs/')}")
    logger.info(f"{'═' * 70}")


if __name__ == "__main__":
    main()
