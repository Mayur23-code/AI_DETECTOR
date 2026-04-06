# =============================================================================
# Generate Mock CICIDS2017 Data for Testing
# File: generate_mock_data.py
# =============================================================================
#
# Creates synthetic CSV files that mimic CICIDS2017 format so the full
# pipeline can be tested without the real (large) dataset.
# =============================================================================

import os
import numpy as np
import pandas as pd

np.random.seed(42)

RAW_DIR = "data/raw/"
os.makedirs(RAW_DIR, exist_ok=True)

# Column names matching CICIDS2017 format (with leading spaces as in the real data)
COLUMNS = [
    " Flow Duration",
    " Total Fwd Packets",
    " Total Backward Packets",
    "Total Length of Fwd Packets",
    " Total Length of Bwd Packets",
    " Fwd Packet Length Max",
    " Fwd Packet Length Min",
    " Fwd Packet Length Mean",
    " Bwd Packet Length Max",
    " Bwd Packet Length Min",
    " Bwd Packet Length Mean",
    " Flow Bytes/s",
    " Flow Packets/s",
    " Flow IAT Mean",
    " Flow IAT Std",
    " Fwd IAT Mean",
    " Bwd IAT Mean",
    " Fwd PSH Flags",
    " Bwd PSH Flags",
    " Fwd URG Flags",
    " Bwd URG Flags",
    " Fwd Header Length",
    " Bwd Header Length",
    " Fwd Packets/s",
    " Bwd Packets/s",
    " Min Packet Length",
    " Max Packet Length",
    " Packet Length Mean",
    " Packet Length Std",
    " Packet Length Variance",
    " FIN Flag Count",
    " SYN Flag Count",
    " RST Flag Count",
    " PSH Flag Count",
    " ACK Flag Count",
    " URG Flag Count",
    " CWE Flag Count",
    " ECE Flag Count",
    " Down/Up Ratio",
    " Average Packet Size",
    " Avg Fwd Segment Size",
    " Avg Bwd Segment Size",
    "Active Mean",
    " Active Std",
    " Active Max",
    " Active Min",
    "Idle Mean",
    " Idle Std",
    " Idle Max",
    " Idle Min",
    " Label",
]

NUM_ROWS = 2000  # small dataset for quick testing
BENIGN_RATIO = 0.7

n_benign = int(NUM_ROWS * BENIGN_RATIO)
n_malicious = NUM_ROWS - n_benign

print(f"Generating mock dataset: {n_benign} benign + {n_malicious} malicious = {NUM_ROWS} total")

# Generate benign traffic (lower values, more uniform)
benign_data = {}
for col in COLUMNS[:-1]:  # exclude Label
    if "Flag" in col or "URG" in col or "PSH" in col:
        benign_data[col] = np.random.choice([0, 1], size=n_benign, p=[0.9, 0.1])
    elif "Ratio" in col:
        benign_data[col] = np.random.uniform(0, 2, size=n_benign)
    elif "Bytes" in col or "Length" in col or "Size" in col:
        benign_data[col] = np.random.exponential(500, size=n_benign)
    elif "Duration" in col:
        benign_data[col] = np.random.exponential(50000, size=n_benign)
    elif "Packets" in col:
        benign_data[col] = np.random.poisson(5, size=n_benign).astype(float)
    elif "IAT" in col or "Mean" in col or "Std" in col:
        benign_data[col] = np.random.exponential(1000, size=n_benign)
    else:
        benign_data[col] = np.random.exponential(100, size=n_benign)
benign_data[" Label"] = ["BENIGN"] * n_benign

# Generate malicious traffic (higher/anomalous values)
ATTACK_TYPES = ["DoS Hulk", "PortScan", "DDoS", "FTP-Patator", "SSH-Patator", "Bot"]
malicious_data = {}
for col in COLUMNS[:-1]:
    if "Flag" in col or "URG" in col or "PSH" in col:
        malicious_data[col] = np.random.choice([0, 1], size=n_malicious, p=[0.4, 0.6])
    elif "Ratio" in col:
        malicious_data[col] = np.random.uniform(0, 10, size=n_malicious)
    elif "Bytes" in col or "Length" in col or "Size" in col:
        malicious_data[col] = np.random.exponential(5000, size=n_malicious)
    elif "Duration" in col:
        malicious_data[col] = np.random.exponential(5000, size=n_malicious)
    elif "Packets" in col:
        malicious_data[col] = np.random.poisson(50, size=n_malicious).astype(float)
    elif "IAT" in col or "Mean" in col or "Std" in col:
        malicious_data[col] = np.random.exponential(100, size=n_malicious)
    else:
        malicious_data[col] = np.random.exponential(1000, size=n_malicious)
malicious_data[" Label"] = np.random.choice(ATTACK_TYPES, size=n_malicious).tolist()

# Combine
benign_df = pd.DataFrame(benign_data)
malicious_df = pd.DataFrame(malicious_data)
df = pd.concat([benign_df, malicious_df], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

# Save as a single CSV (simulating CICIDS2017)
out_path = os.path.join(RAW_DIR, "mock_cicids2017.csv")
df.to_csv(out_path, index=False)
print(f"Mock dataset saved → {out_path}")
print(f"Shape: {df.shape}")
print(f"Label distribution:\n{df[' Label'].value_counts()}")
