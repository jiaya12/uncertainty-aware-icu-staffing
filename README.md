# Risk-Calibrated ICU Staffing via Predictive Demand Modeling

This repository contains the official implementation of our paper, detailing a risk-calibrated nurse scheduling framework driven by patient-level deterioration predictions.

## 📊 Dataset Access (MIMIC-IV)
This project utilizes the **MIMIC-IV (version 3.0)** dataset. Due to data privacy regulations and user agreement requirements, the original raw data cannot be shared publicly in this repository. 
* Researchers can request access to the complete dataset via [PhysioNet](https://physionet.org/content/mimiciv/3.0/).
* **Demo Data Provided:** To facilitate immediate code evaluation and reproducibility for reviewers, we have included a synthetic dataset (`demo_data.csv`). This demo data mirrors the exact structure and distribution of the outputs generated after Step 2 (Calibration), allowing you to execute the operational staffing simulations without requiring PhysioNet credentials.

> **Note:** Please ensure that all data files (or the provided demo data) are placed in the same root directory as the execution scripts before running the pipeline.

## 🚀 Pipeline and Usage

Our complete experimental pipeline is divided into the following sequential steps:

### Step 1: Data Preprocessing & Predictive Modeling
Our raw data preprocessing pipeline is adapted from the excellent [MIMIC-sepsis repository](https://github.com/yongh7/MIMIC-sepsis). We perform data cleaning, integration, and feature extraction based on their established protocols. 
* **Script:** `vasopressor.py`
* **Description:** We modified the original `benchmark.py` to focus exclusively on the **vasopressor requirement prediction task**. This script retains the specific features required for our downstream operational tasks and generates predictive risk trajectories.
* **Models Evaluated:** Running this script will output and compare the predictive performance of Logistic Regression, LSTM, and Transformer models.

### Step 2: Risk Calibration
* **Script:** `calibrated_pred.py`
* **Description:** This script takes the raw predictive probabilities from the selected model and applies our calibration mechanisms to align the predictions with real-world operational reliability requirements. *(Note: The provided demo data represents the output of this step).*

### Step 3: Micro-Level Case Study (96-Hour Surge Simulation)
* **Script:** `fuc.py`
* **Description:** Execute this script to simulate the system's response to an extreme 96-hour emergency surge scenario. 
* **Output:** Generates the highly detailed 4-panel operational analysis figure (**Figure 6** in the manuscript).

### Step 4: Macro-Level Multi-Policy Evaluation
* **Script:** `main.py`
* **Description:** This script executes the core operational framework, running the comprehensive comparative analysis across all staffing strategies (Deterministic, Reactive, Stochastic, and Ours).
* **Output:** Generates all remaining main figures, ablation study plots, and quantitative performance tables presented in the paper.

## ⚙️ Requirements
* Python 3.8+
* [Add your specific packages here, e.g., `torch`, `pandas`, `scikit-learn`, `matplotlib`, `numpy`]
