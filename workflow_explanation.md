# AI Detector Project Workflow & Pipeline Explanation

This document provides a comprehensive end-to-end explanation of the AI_DETECTOR project pipeline. It breaks down the workflow, explains the purpose and relevance of each file to the overall project requirements, and estimates the time required for each phase.

## 1. Project Requirements & Relevance
The overarching goal of this project is to build a **Robust Cybersecurity Intrusion Detection System**. The requirements dictate:
1. **Detecting Malicious Traffic:** Using a BERT classifier on the CICIDS2017 dataset.
2. **Generating Adversarial Attacks:** Using a Conditional WGAN-GP to generate adversarial malicious headers that might evade detection.
3. **Evaluating Vulnerability:** Measuring the Attack Success Rate (ASR) to see how vulnerable the baseline model is.
4. **Improving Robustness:** Performing adversarial retraining to create a hardened, more robust model and validating the improvement.

The pipeline is perfectly mapped to these requirements with dedicated scripts for data prep, baseline training, adversarial data generation, and comparative retraining.

---

## 2. End-to-End Pipeline Flow Chart

Below is a flowchart representing the sequential execution of the unified pipeline managed by `run_pipeline.py`.

```mermaid
flowchart TD
    RawData[(Raw CICIDS2017 Data \n CSV format)] --> P1

    subgraph Data Prep
    P1[Phase 1: preprocess.py]
    end
    
    P1 --> ProcessedData[(Processed Datasets \n Train/Val/Test)]

    subgraph Baseline Model
    ProcessedData --> P2[Phase 2: train.py]
    P2 --> BaselineBERT{Baseline \n BERT Model}
    end

    subgraph Adversarial Generation
    ProcessedData --> P3[Phase 3: wgan_gp.py]
    P3 --> WGANGP{WGAN-GP \n Generator}
    WGANGP --> P4[Phase 4: generate_adversarial.py]
    P4 --> AdvSamples[(Adversarial \n Samples CSV)]
    end

    BaselineBERT --> P5
    AdvSamples --> P5
    
    subgraph Evaluation & Hardening
    P5[Phase 5: evaluate_asr.py]
    P5 --> ASR1{ASR Before Retraining}
    
    ProcessedData --> P6[Phase 6 & 7: retrain_adversarial.py]
    AdvSamples --> P6
    BaselineBERT --> P6
    P6 -.-> RetrainedBERT{Robust \n Retrained BERT}
    RetrainedBERT --> P7[Compare ASR]
    ASR1 --> P7
    end
    
    P7 --> SummaryReport[(Final Comparison JSON & Charts)]
```

---

## 3. Detailed Phase-by-Phase Breakdown and Estimated Times

*Note: Time estimates assume the use of a standard consumer GPU (e.g., NVIDIA RTX 3060/4060 or equivalent). CPU execution will take significantly longer.*

### **Phase 1: Data Preprocessing**
* **File executing:** `preprocess.py`
* **What it does:** Loads the raw CICIDS2017 CSV files from `data/raw/`, cleans anomalies/missing values, selects relevant features, encodes labels, and converts numerical features into a pseudo-text format that BERT can ingest. Finally, it splits data into train, val, and test sets stored in `data/processed/`.
* **Relevance:** Foundational step. Deep learning models like BERT require clean, uniformly structured, and tokenizable text.
* **Estimated Time:** 2 - 5 Minutes.

### **Phase 2: Baseline BERT Training**
* **File executing:** `train.py`
* **What it does:** Loads the processed text dataset, instantiates a pre-trained BERT model sequence classifier, and fine-tunes it for binary classification (Benign vs. Malicious). Saves the weights to `outputs/best_model/`.
* **Relevance:** Fulfills Requirement 1. This creates the baseline IDS that we will later try to "fool."
* **Estimated Time:** 1.5 - 3 Hours (assuming 20 epochs, `BATCH_SIZE`=16, `MAX_LENGTH`=128, on 50k samples).

### **Phase 3: WGAN-GP Adversarial Training**
* **File executing:** `wgan_gp.py`
* **What it does:** Isolates only the *malicious* records from the training data. It trains a Conditional Wasserstein GAN with Gradient Penalty (WGAN-GP). The generator learns the distribution of malicious traffic features while a critic tries to tell real from fake. Outputs weight files to `outputs/wgan_gp/`.
* **Relevance:** Fulfills Requirement 2. Generative adversarial networks are highly effective at simulating zero-day attacks and subtle mutations that typical rule-based systems or baseline models miss.
* **Estimated Time:** 1 - 2 Hours (Assuming 200 GAN epochs and 5 critic updates per generator step).

### **Phase 4: Generating Adversarial Samples**
* **File executing:** `generate_adversarial.py`
* **What it does:** Uses the trained WGAN-GP generator to synthesize a new batch of 1,000 "fake" (adversarial) malicious headers. It ensures the mutations only target non-functional/non-critical fields so the attack remains logically functional but statistically evasive. Saves them as `adversarial_samples.csv`.
* **Relevance:** Translates the trained WGAN-GP into concrete, testable CSV text data that the BERT model can process.
* **Estimated Time:** < 1 Minute.

### **Phase 5: Baseline Vulnerability Evaluation**
* **File executing:** `evaluate_asr.py`
* **What it does:** Loads the Baseline BERT model (from Phase 2) and feeds it the adversarial samples (from Phase 4). It calculates the Attack Success Rate (ASR)—the percentage of malicious adversarial samples that the baseline model incorrectly classified as benign.
* **Relevance:** Fulfills Requirement 3. Establishes the metric of vulnerability. High ASR means the baseline model is easily fooled by the GAN.
* **Estimated Time:** 1 - 2 Minutes.

### **Phase 6 & 7: Adversarial Retraining and Comparison**
* **File executing:** `retrain_adversarial.py`
* **What it does:** Loads the processed train data AND appends the newly generated adversarial samples. It then starts another training cycle (either from scratch or resuming from the baseline) to teach the model to identify the edge-case synthetic threats. Afterward, it evaluates this new model's ASR against the adversarial set and outputs comparison charts and metrics (`outputs/final_comparison.json`, `outputs/comparison_chart.png`).
* **Relevance:** Fulfills Requirement 4. Closes the loop. It demonstrates the utility of the system by proving that retraining on GAN-generated data creates a more robust, hardened classifier with a significantly lowered ASR.
* **Estimated Time:** 2 - 3.5 Hours (The dataset is now larger so epochs take slightly longer).

### **Phase 8: Execution Wrapper**
* **File executing:** `run_pipeline.py`
* **What it does:** Acts as the master orchestrator. It sequentially unifies Phases 1 through 7 into a single execution command with centralized, timestamped logging (`logs/`).
* **Relevance:** High software-engineering standard. Makes the project reproducible, modular, and easy to run without requiring the user to track independent outputs manually.

---

## 4. File Structure Integration Summary

Here is how the inputs and outputs flow between the key files:

| Creating Script | Output Artifact | Consuming Script(s) |
| :--- | :--- | :--- |
| `preprocess.py` | `data/processed/*.csv` | `train.py`, `wgan_gp.py`, `retrain_adversarial.py` |
| `train.py` | `outputs/best_model/` | `evaluate_asr.py`, `predict.py` |
| `wgan_gp.py` | `outputs/wgan_gp/*.pt` | `generate_adversarial.py` |
| `generate_adversarial.py` | `outputs/adversarial_samples.csv` | `evaluate_asr.py`, `retrain_adversarial.py` |
| `evaluate_asr.py` | `outputs/asr_before_retraining.json` | `retrain_adversarial.py` |
| `retrain_adversarial.py` | `outputs/retrained_model/`, `.png`, `.json` | Final Delivery / Analysis |

## 5. Total Processing Time Expectations
If a user were to run `python run_pipeline.py` from start to finish on a GPU machine, they should allocate approximately **5 to 8 hours** of continuous compute time. The majority of this time is sunk into Phase 2 (BERT finetuning), Phase 3 (GAN training), and Phase 6 (BERT retraining). The logger is set up to continuously pipe updates to the `logs/` folder so you can continuously monitor progress without interrupting the flow.
