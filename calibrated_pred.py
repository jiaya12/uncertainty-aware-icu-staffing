import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
import pandas as pd
from sklearn.isotonic import IsotonicRegression
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

def plot_calibration_curve(y_true, y_prob, title="Calibration Curve"):
    """
    plot reliability diagram for diagnostic
    """

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy='uniform')
    
    # calculate Brier Score (lower is better, similar to MSE)
    score = brier_score_loss(y_true, y_prob)
    

    plt.figure(figsize=(8, 6))
    

    plt.plot([0, 1], [0, 1], linestyle='--', label='Perfectly Calibrated', color='gray')
    

    plt.plot(prob_pred, prob_true, marker='.', label=f'LSTM Model (Brier={score:.4f})')
    
    plt.xlabel('Mean Predicted Probability (LSTM Output)')
    plt.ylabel('Fraction of Positives (Real Risk)')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

df = pd.read_csv('vasopressor_val_predictions_with_time_linear.csv')
plot_calibration_curve(df['true_event'], df['predicted_prob'], title="Before Calibration")



splitter = GroupShuffleSplit(test_size=0.5, n_splits=1, random_state=42)
split_idx = splitter.split(df, groups=df['stay_id'])
train_idxs, test_idxs = next(split_idx)

calib_df = df.iloc[train_idxs].copy()  
eval_df = df.iloc[test_idxs].copy()    

print(f"Calibration Set size: {len(calib_df)} rows ({calib_df['stay_id'].nunique()} patients)")
print(f"Evaluation Set size:  {len(eval_df)} rows ({eval_df['stay_id'].nunique()} patients)")


X_calib = calib_df["predicted_prob"].values
y_calib = calib_df["true_event"].values 

iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip')
iso_reg.fit(X_calib, y_calib)


X_eval = eval_df["predicted_prob"].values
y_eval = eval_df["true_event"].values


probs_calibrated = iso_reg.predict(X_eval)


eval_df["calibrated_prob"] = probs_calibrated


print("\n=== Calibration Performance (Evaluation Set) ===")
brier_before = brier_score_loss(y_eval, X_eval)
brier_after = brier_score_loss(y_eval, probs_calibrated)
print(f"Brier Score Before: {brier_before:.4f}")
print(f"Brier Score After:  {brier_after:.4f} (Lower is better)")

plt.figure(figsize=(10, 6))
plt.plot([0, 1], [0, 1], "k:", label="Perfectly Calibrated")

# Before
prob_true, prob_pred = calibration_curve(y_eval, X_eval, n_bins=10)
plt.plot(prob_pred, prob_true, "s-", label=f"Before (Brier={brier_before:.4f})")

# After
prob_true_cal, prob_pred_cal = calibration_curve(y_eval, probs_calibrated, n_bins=10)
plt.plot(prob_pred_cal, prob_true_cal, "o-", label=f"After (Brier={brier_after:.4f})")

plt.ylabel("Fraction of positives")
plt.xlabel("Mean predicted probability")
plt.title("Reliability Diagram: Calibration Effect")
plt.legend()
plt.grid(True)
plt.show()

eval_df.to_csv("vasopressor_eval_calibrated.csv", index=False)
print("Saved calibrated evaluation data to 'vasopressor_eval_calibrated.csv'")
