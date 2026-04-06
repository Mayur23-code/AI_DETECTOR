# BERT-Based Intrusion Detection System (CICIDS2017)

## Project Structure
```
bert/
├── data/
│   ├── raw/                  ← place your CICIDS2017 CSV files here
│   └── processed/            ← auto-created by preprocess.py
├── outputs/                  ← auto-created by train.py
│   ├── best_model/           ← saved BERT checkpoint
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── test_metrics.json
├── preprocess.py
├── model.py
├── train.py
├── predict.py
└── requirements.txt
```

---

## Step-by-Step Setup (run these in your venv terminal)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place your dataset
Download CICIDS2017 from:
https://www.unb.ca/cic/datasets/ids-2017.html

Place all CSV files inside:
```
bert/data/raw/
```

### 3. Preprocess the data
```bash
python preprocess.py
```
This will:
- Load and merge all CSVs
- Handle missing values and infinities
- Convert numeric features to BERT-readable text
- Encode labels (0=benign, 1=malicious)
- Save train/val/test splits to data/processed/

### 4. Train the model
```bash
python train.py
```
This will:
- Fine-tune bert-base-uncased for 3 epochs
- Save the best model checkpoint to outputs/best_model/
- Plot training curves and confusion matrix

### 5. Run sample predictions
```bash
python predict.py
```

---

## Configuration Tips

| Parameter    | File          | Default | Tip                              |
|-------------|---------------|---------|----------------------------------|
| SAMPLE_SIZE | preprocess.py | 50,000  | Set None for full dataset        |
| EPOCHS      | train.py      | 3       | Increase to 5 for better results |
| BATCH_SIZE  | train.py      | 16      | Reduce to 8 if OOM error         |
| MAX_LENGTH  | model.py      | 128     | Lower = faster, less context     |

---

## Common Errors & Fixes

**OOM (Out of Memory)**
→ Reduce BATCH_SIZE to 8 in train.py

**FileNotFoundError for CSVs**
→ Check that your CSV files are in bert/data/raw/

**Column not found errors**
→ Open your CSV and check exact column names; update FEATURE_COLUMNS in preprocess.py

**BERT download fails**
→ Check internet connection; the first run downloads ~420 MB