import argparse
import pandas as pd
import numpy as np
import os
import random
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from typing import Dict, Tuple

# Assumes these local modules are available in the current environment.
from data_processor1 import TimeSeriesDataProcessor
from linear_model import LinearTimeSeriesModel
from lstm_model import LSTMModel
from transformer_model import TimeSeriesTransformer

def set_random_seeds(seed=42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    np.set_printoptions(precision=3, suppress=True)
    print(f"Random seeds set to {seed}")

def load_data(data_path: str) -> pd.DataFrame:
    print(f"Loading data from {data_path}...")
    return pd.read_csv(data_path)

def get_vasopressor_features(df: pd.DataFrame) -> list:
    """Get feature columns specifically for Vasopressor prediction"""
    # Exclude columns that contain future information, target leakage, or the target itself.
    exclude_columns = [
        'stay_id',      # ID
        'timestep',     # Time index
        'vasopressor',  # Target for the current task
        'vaso_median',  # Target-related variable
        'vaso_max',     # Target-related variable
        'morta_hosp',   # Future outcome
        'morta_90',     # Future outcome
        'los'           # Future outcome
    ]
    
    # Keep mechvent and septic_shock as features if they are present in the dataframe,
    # since using complication indicators to predict vasopressor need is clinically reasonable.
    return [col for col in df.columns if col not in exclude_columns]

def split_data(df: pd.DataFrame, train_ratio: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split data by patient ID"""
    patient_ids = df['stay_id'].unique()
    train_size = int(len(patient_ids) * train_ratio)
    
    rs = np.random.RandomState(42)
    shuffled_ids = patient_ids.copy()
    rs.shuffle(shuffled_ids)
    
    train_ids = shuffled_ids[:train_size]
    val_ids = shuffled_ids[train_size:]
    
    train_df = df[df['stay_id'].isin(train_ids)]
    val_df = df[df['stay_id'].isin(val_ids)]
    
    print(f"\nTrain set: {len(train_ids)} patients")
    print(f"Val set: {len(val_ids)} patients")
    return train_df, val_df

def evaluate_classification(targets: np.ndarray, predictions: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Calculate classification metrics (AUROC, AUPRC, Accuracy)"""
    binary_predictions = (predictions >= threshold).astype(int)
    accuracy = np.mean(binary_predictions == targets)
    
    # Handle possible undefined metrics when targets contain only one class.
    try:
        auroc = roc_auc_score(targets, predictions)
        auprc = average_precision_score(targets, predictions)
    except ValueError:
        auroc = 0.0
        auprc = 0.0
        
    return {
        'auroc': auroc,
        'auprc': auprc,
        'accuracy': accuracy
    }

def run_vasopressor_benchmark(model_type: str, include_treatments: bool, 
                             prediction_horizon: int, random_state: int,
                             regularization: str, alpha: float):
    
    task = 'vasopressor' # Hardcoded
    task_type = 'classification'
    
    # 1. Load Data
    data_path = "processed_files/patient_timeseries_v4.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at {data_path}")
        
    df = load_data(data_path)
    features = get_vasopressor_features(df)
    
    # 2. Filter Treatments if requested
    if not include_treatments:
        # Define treatment-related variables.
        treatment_vars = ['mechvent', 'abx_given', 'hours_since_first_abx', 
                          'num_abx', 'fluid_total', 'fluid_step', 'peep', 
                          'tidal_volume', 'minute_volume', 'peak_inspiratory_pressure', 
                          'mean_airway_pressure']
        features = [f for f in features if f not in treatment_vars]
        print("Excluded treatment variables from features.")

    # 3. Initialize Processor
    print(f"\nInitializing processor for Vasopressor task (Horizon: {prediction_horizon}h)...")
    processor = TimeSeriesDataProcessor(
        features=features,
        task=task,
        window_size=6,
        prediction_horizon=prediction_horizon
    )

    # 4. Split and Prepare
    train_df, val_df = split_data(df)
    
    print("Processing data (this might take a moment)...")
    train_features, train_targets = processor.prepare_data(train_df)
    val_features, val_targets, val_times, val_stay_ids, val_sofas, val_lactates = processor.prepare_data(
        val_df,
        return_meta=True)

    # Safety check for empty data.
    if len(train_features) == 0:
        raise ValueError(f"Train data is empty! prediction_horizon={prediction_horizon} might be too large for the available data duration.")

    train_features_norm, val_features_norm = processor.normalize_features(train_features, val_features)
    
    # 5. Model Setup
    batch_size = 32 if model_type in ['lstm', 'transformer'] else None
    print(f"\nTraining {model_type} model...")
    
    if model_type == 'linear':
        print("Using Logistic Regression")
        model = LinearTimeSeriesModel(
            task_type='classification', 
            random_state=random_state,
            regularization=None, # LogisticRegression usually handles the penalty internally or through kwargs.
            alpha=alpha
        )
    elif model_type == 'lstm':
        input_dim = train_features_norm.shape[2]
        model = LSTMModel(task_type='classification', input_dim=input_dim, dropout=0.5)
    elif model_type == 'transformer':
        model = TimeSeriesTransformer(task_type='classification')
    else:
        raise ValueError(f"Invalid model type: {model_type}")
    
    # 6. Training & Prediction
    if batch_size:
        model.fit(train_features_norm, train_targets, batch_size=batch_size)
        train_preds = model.predict(train_features_norm, batch_size=batch_size)
        val_preds = model.predict(val_features_norm, batch_size=batch_size)
    else:
        model.fit(train_features_norm, train_targets)
        train_preds = model.predict(train_features_norm)
        val_preds = model.predict(val_features_norm)

    val_df_out = pd.DataFrame({
    "stay_id": val_stay_ids,
    "time": val_times,
    "sofa": val_sofas,
    "lactate": val_lactates,
    "predicted_prob": val_preds,
    "true_event": val_targets})
    assert len(val_stay_ids) == len(val_times) == len(val_targets) == len(val_preds)
    assert not np.any(pd.isnull(val_times))
    assert set(np.unique(val_targets)).issubset({0, 1})
    pred_csv_filename = f"vasopressor_val_predictions_with_time_{model_type}.csv"
    val_df_out.to_csv(pred_csv_filename, index=False)
    print(f"\nValidation predictions saved to vasopressor_val_predictions_with_time_{model_type}.csv")



    # 7. Evaluation
    metrics = {
        'train': evaluate_classification(train_targets, train_preds),
        'val': evaluate_classification(val_targets, val_preds)
    }
    
    # Baseline (Majority Class)
    majority_pred = train_targets.mean() > 0.5
    baseline_train = np.ones_like(train_targets) * majority_pred
    baseline_val = np.ones_like(val_targets) * majority_pred
    
    baseline_metrics = {
        'train': evaluate_classification(train_targets, baseline_train),
        'val': evaluate_classification(val_targets, baseline_val)
    }

    # 8. Print Results
    print("\n" + "="*40)
    print(f"RESULTS: Vasopressor Prediction (Horizon: {prediction_horizon}h)")
    print("="*40)
    print(f"Model: {model_type} | Treatments Included: {include_treatments}")
    
    for split in ['train', 'val']:
        print(f"\n--- {split.upper()} SET ---")
        print(f"AUROC: {metrics[split]['auroc']:.4f} (Baseline: {baseline_metrics[split]['auroc']:.4f})")
        print(f"AUPRC: {metrics[split]['auprc']:.4f} (Baseline: {baseline_metrics[split]['auprc']:.4f})")
        print(f"Acc  : {metrics[split]['accuracy']:.4f}")

    # Save logic simplified
    result_row = {
        'model': model_type,
        'horizon': prediction_horizon,
        'treatments': include_treatments,
        'val_auroc': metrics['val']['auroc'],
        'val_auprc': metrics['val']['auprc']
    }
    csv_filename = f"vasopressor_result_{model_type}.csv"
    pd.DataFrame([result_row]).to_csv(csv_filename, index=False)
    print(f"\nResult saved to vasopressor_result.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MIMIC-IV Vasopressor Benchmark")
    
    parser.add_argument("--prediction_horizon", type=int, default=6, 
                        help="Hours ahead to predict (e.g., 6, 12, 24)")
    parser.add_argument("--model_type", type=str, default="linear", choices=['linear', 'lstm', 'transformer'],
                        help="Model architecture to use")
    parser.add_argument("--include_treatments", type=bool, default=True, 
                        help="Whether to use treatment info as input features")
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--regularization", type=str, default="ridge")
    parser.add_argument("--alpha", type=float, default=1.0)
    
    args = parser.parse_args()

    set_random_seeds(args.random_state)
    
    # Display the current prediction horizon for easier debugging.
    print(f"Prediction Horizon: {args.prediction_horizon} hours")
    
    run_vasopressor_benchmark(
        model_type=args.model_type,
        include_treatments=args.include_treatments,
        prediction_horizon=args.prediction_horizon,
        random_state=args.random_state,
        regularization=args.regularization,
        alpha=args.alpha
    )
