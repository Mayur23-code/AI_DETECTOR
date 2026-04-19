# BERT-Based Intrusion Detection System with WGAN-GP Adversarial Training

## Project Structure
```
AI_DETECTOR/
├── data/
│   ├── raw/                        ← place CICIDS2017 CSVs here
│   └── processed/                  ← auto-created by preprocess.py
├── outputs/
│   ├── best_model/                 ← BERT baseline checkpoint
│   ├── retrained_model/            ← adversarially retrained BERT
│   ├── wgan_gp/                    ← WGAN-GP generator + critic
│   │   ├── generator.pt
│   │   ├── critic.pt
│   │   ├── norm_params.json
│   │   └── wgan_gp_losses.png
│   ├── adversarial_samples.csv     ← 1000 generated adversarial headers
│   ├── training_curves.png
│   ├── retrain_curves.png
│   ├── confusion_matrix.png
│   ├── comparison_chart.png        ← ASR before vs after bar chart
│   ├── test_metrics.json
│   ├── asr_before_retraining.json
│   └── final_comparison.json
├── logs/                           ← timestamped pipeline logs
│   └── pipeline_YYYYMMDD_HHMMSS.log
├── preprocess.py                   ← Phase 1: data loading & cleaning
├── model.py                        ← BERT dataset + model definitions
├── train.py                        ← Phase 2: BERT training
├── predict.py                      ← sample inference
├── wgan_gp.py                      ← Phase 3: Conditional WGAN-GP
├── generate_adversarial.py         ← Phase 4: adversarial generation
├── evaluate_asr.py                 ← Phase 5: ASR measurement
├── retrain_adversarial.py          ← Phase 6-7: retraining + comparison
├── run_pipeline.py                 ← master orchestrator (all 8 phases)
├── logger_config.py                ← centralized logging config
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place your dataset
Download CICIDS2017 from: https://www.unb.ca/cic/datasets/ids-2017.html

Place all CSV files inside `data/raw/`

### 3. Run the full pipeline (all 8 phases)
```bash
python run_pipeline.py
```

Or resume from a specific phase:
```bash
python run_pipeline.py --skip-to 3   # skip to Phase 3 (WGAN-GP training)
```

---

## Pipeline Phases

| Phase | Script | Description |
|-------|--------|-------------|
| **1** | `preprocess.py` | Load CICIDS2017, clean, encode labels, convert to BERT text |
| **2** | `train.py` | Fine-tune BERT for binary classification (benign/malicious) |
| **3** | `wgan_gp.py` | Train Conditional WGAN-GP on malicious headers |
| **4** | `generate_adversarial.py` | Generate 1000 adversarial headers (non-functional field modification) |
| **5** | `evaluate_asr.py` | Measure Attack Success Rate (ASR) before retraining |
| **6** | `retrain_adversarial.py` | Retrain BERT with augmented training data |
| **7** | `retrain_adversarial.py` | Compare ASR before vs after retraining |
| **8** | `run_pipeline.py` | Generate final summary table |

### Running phases individually
```bash
python preprocess.py              # Phase 1
python train.py                   # Phase 2
python wgan_gp.py                 # Phase 3
python generate_adversarial.py    # Phase 4
python evaluate_asr.py            # Phase 5
python retrain_adversarial.py     # Phase 6+7
```

---

## Configuration

| Parameter | File | Default | Tip |
|-----------|------|---------|-----|
| SAMPLE_SIZE | preprocess.py | 50,000 | Set `None` for full dataset |
| EPOCHS | train.py | 3 | Increase/Reduce according to GPU |
| BATCH_SIZE | train.py | 16 | Increase/Reduce to 4-64 accordingly (Make sure it does not it OOM) |
| MAX_LENGTH | model.py | 128 | Lower = faster, less context |
| GAN_EPOCHS | wgan_gp.py | 200 | More = better generation quality |
| N_CRITIC | wgan_gp.py | 5 | Critic updates per generator step |
| NUM_ADVERSARIAL | generate_adversarial.py | 1000 | Number of adversarial samples |

---

## Logging

All modules use the centralized logger (`logger_config.py`). Logs go to:
- **Console**: INFO level and above
- **File**: DEBUG level and above → `logs/pipeline_YYYYMMDD_HHMMSS.log`

---

## Output Artifacts

After a full run, `outputs/` will contain:
- **best_model/**: Baseline BERT checkpoint
- **retrained_model/**: Adversarially retrained BERT
- **wgan_gp/**: WGAN-GP weights + normalization params
- **adversarial_samples.csv**: 1000 generated adversarial headers
- **final_comparison.json**: ASR before vs after + clean test metrics
- **comparison_chart.png**: Visual comparison bar chart
- Various training curve and confusion matrix plots

---

## Common Errors & Fixes

**OOM (Out of Memory)**
→ Reduce `BATCH_SIZE` to 8 in `train.py` and `retrain_adversarial.py`

**FileNotFoundError for CSVs**
→ Check that your CSV files are in `data/raw/`

**Column not found errors**
→ Open your CSV and check exact column names; update `FEATURE_COLUMNS` in `preprocess.py`

**BERT download fails**
→ Check internet connection; the first run downloads ~420 MB

**Generator checkpoint not found**
→ Run `python wgan_gp.py` (Phase 3) before `python generate_adversarial.py` (Phase 4)