# An Uncertainty-Aware Framework for ICU Staffing

This repository contains the official implementation of our paper, detailing a risk-calibrated nurse scheduling framework driven by patient-level deterioration predictions.

Paper was accepted by ECML-PKDD, 2026. If you find our work useful, please consider citing our paper:
Jiayan Yang, Ad Feelders, and Arno Siebes. "From Clinical Risk Prediction to Operational Decisions: An Uncertainty-Aware Framework for ICU Staffing." ECML PKDD 2026, Lecture Notes in Computer Science, vol. 16948, pp. 289–305, Springer, 2027.
Paper: https://doi.org/10.1007/978-3-032-37679-4_17 

```bibtex
@inproceedings{yang2027clinical,
  title     = {From Clinical Risk Prediction to Operational Decisions:
               An Uncertainty-Aware Framework for ICU Staffing},
  author    = {Yang, Jiayan and Feelders, Ad and Siebes, Arno},
  booktitle = {Machine Learning and Knowledge Discovery in Databases.
               Research Track and Applied Data Science Track},
  series    = {Lecture Notes in Computer Science},
  volume    = {16948},
  pages     = {289--305},
  year      = {2027},
  publisher = {Springer},
  doi       = {10.1007/978-3-032-37679-4_17}
}
```

## Dataset (MIMIC-IV)
This project uses the **MIMIC-IV (version 3.0)** dataset. Due to data privacy regulations and user agreement requirements, the original raw data cannot be shared publicly in this repository. 
* Researchers can request access to the complete dataset via [PhysioNet](https://physionet.org/content/mimiciv/3.0/).
* **Demo Data Provided:** To facilitate immediate code evaluation and reproducibility for reviewers, we have included a synthetic dataset (`demo_data.csv`). This demo data mirrors the exact structure and distribution of the outputs generated after Step 2 (Calibration), allowing you to execute the operational staffing simulations without requiring PhysioNet credentials.

> **Note:** Please ensure that all data files (or the provided demo data) are placed in the same root directory as the execution scripts before running the pipeline.

## Usage
Our experiment is divided into the following sequential steps:

### Step 1: Data Preprocessing & Predictive Modeling
Our raw data preprocessing pipeline is adapted from the excellent [MIMIC-sepsis repository](https://github.com/yongh7/MIMIC-sepsis). We perform data cleaning, integration, and feature extraction based on their established protocols. 
* **Description:** We modified the original `benchmark.py` to focus exclusively on the **Vasopressor Requirement (VR) prediction task**. This script retains the specific features required for our downstream operational tasks and generates predictive risk trajectories.
* **Models Evaluated:** Running this script will output and compare the predictive performance of Logistic Regression, LSTM, and Transformer models.
* **Script:** `vasopressor.py`

### Step 2: Risk Calibration
* **Description:** This script takes the raw predictive probabilities from the selected model and applies our calibration mechanisms to align the predictions with real-world operational reliability requirements. *(Note: The provided demo data represents the output of this step).*
*  **Script:** `calibrated_pred.py`

### Data Preparation
Before running the evaluation steps, you need to prepare the predictive risk data. You can achieve this by either:
* Executing `generate_demo.py` to create a fresh synthetic clinical dataset.
* Or simply using the provided `demo_data.csv` for immediate, out-of-the-box execution.
* Or using generated data from Step 2.

### Step 3: Micro-Level Case Study (96-Hour Surge Scenario)
* **Description:** Execute this script to simulate the system's operational response to an extreme 96-hour emergency surge scenario. *(Note: This script also includes core functions that are imported and utilized by the experiment pipeline).*
* **Output:** Generates the highly detailed 4-panel operational analysis case study (**Figure 6** in the manuscript).
* **Script:** `utils.py`

### Step 4: Macro-Level Multi-Policy Evaluation
* **Description:** This script runs the comprehensive comparative analysis across all staffing strategies (Deterministic, Reactive, Stochastic, and Ours).
* **Output:** Generates all remaining main figures, ablation study plots, and quantitative performance tables presented in the paper.
* **Script:** `main.py` (executing functions from `experiments.py`)

> **Output Note:** All generated plots, charts, and visual figures from Step 3 and Step 4 will be automatically saved into the `figures/` directory within your project root.

## Requirements
* Python 3.8+
