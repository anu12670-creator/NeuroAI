import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed/expanded_dataset_v3")
PREDICTION_FILE = Path("results/neuroai_v3_test_predictions_threshold_047.csv")

X = np.load(DATA_PATH / "X.npy", mmap_mode="r")
pred = pd.read_csv(PREDICTION_FILE)

channel_names = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ", "P7-T7", "T7-FT9",
    "FT9-FT10", "FT10-T8"
]

print("Prediction columns:", pred.columns.tolist())

# Identify CHB05 normal windows.
patient_col = next(
    c for c in pred.columns
    if "patient" in c.lower()
)
label_col = next(
    c for c in pred.columns
    if c.lower() in ["true_label", "actual_label", "y_true", "actual"]
)
pred_col = next(
    c for c in pred.columns
    if c.lower() in ["predicted_label", "y_pred", "prediction"]
)
index_col = next(
    c for c in pred.columns
    if c.lower() in ["window_index", "index", "dataset_index"]
)

patient = pred[patient_col].astype(str).str.lower()
actual = pred[label_col].astype(int)
predicted = pred[pred_col].astype(int)

normal = (patient == "chb05") & (actual == 0)

false_positive = np.where(
    normal & (predicted == 1)
)[0]

true_negative = np.where(
    normal & (predicted == 0)
)[0]

fp_indices = pred.iloc[false_positive][index_col].astype(int).to_numpy()
tn_indices = pred.iloc[true_negative][index_col].astype(int).to_numpy()

print("\nCHB05 FALSE POSITIVES:", len(fp_indices))
print("CHB05 TRUE NEGATIVES:", len(tn_indices))

if len(fp_indices) == 0 or len(tn_indices) == 0:
    raise ValueError("One comparison group is empty.")

def calculate_channel_std(indices):
    values = np.asarray(X[indices], dtype=np.float32)
    return np.median(np.std(values, axis=2), axis=0)

fp_std = calculate_channel_std(fp_indices)
tn_std = calculate_channel_std(tn_indices)

result = pd.DataFrame({
    "channel": channel_names,
    "false_positive_median_std": fp_std,
    "true_negative_median_std": tn_std
})

result["FP_to_TN_ratio"] = (
    result["false_positive_median_std"] /
    (result["true_negative_median_std"] + 1e-12)
)

result = result.sort_values(
    "FP_to_TN_ratio",
    ascending=False
)

output = "results/chb05_false_positive_channel_comparison.csv"
result.to_csv(output, index=False)

print("\nFALSE POSITIVE VS TRUE NEGATIVE CHANNEL COMPARISON")
print(result.round(6).to_string(index=False))
print("\nSaved:", output)