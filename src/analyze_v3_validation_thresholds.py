
import os
import numpy as np
import pandas as pd
import tensorflow as tf

# 1. PATHS
DATA_DIR = "data/processed/expanded_dataset_v3/"
MODEL_PATH = "models/neuroai_v3_best.keras"
NORM_PATH = "models/neuroai_v3_normalization.npz"
RESULT_DIR = "results"

BATCH_SIZE = 64

print("\nLOADING V3 VALIDATION DATA")

# 2. LOAD DATA
X = np.load(DATA_DIR + "X.npy", mmap_mode="r")
y = np.load(DATA_DIR + "y.npy")

split = np.load(DATA_DIR + "patient_split_indices.npz")
val_idx = split["val_idx"]

norm = np.load(NORM_PATH)
mean = norm["mean"].astype(np.float32)
std = norm["std"].astype(np.float32)

print("Validation windows:", len(val_idx))
print("Validation patients:", np.unique(
    np.load(DATA_DIR + "patients.npy")[val_idx]
))

# 3. LOAD V3 MODEL
print("\nLOADING V3 MODEL")
model = tf.keras.models.load_model(MODEL_PATH)

if model.input_shape != (None, 2560, 22):
    raise ValueError("Unexpected V3 model input shape")

# 4. GENERATE VALIDATION PREDICTIONS
predictions = []

print("\nGENERATING VALIDATION PREDICTIONS")

for start in range(0, len(val_idx), BATCH_SIZE):
    batch_ids = val_idx[start:start + BATCH_SIZE]

    batch = np.asarray(X[batch_ids], dtype=np.float32)

    # Channels first -> channels last
    batch = np.transpose(batch, (0, 2, 1))

    # Same training-only normalization
    batch = (batch - mean.reshape(1, 1, 22)) / std.reshape(1, 1, 22)

    probs = model.predict(batch, verbose=0).reshape(-1)
    predictions.extend(probs)

    print(
        "Processed:",
        min(start + BATCH_SIZE, len(val_idx)),
        "/",
        len(val_idx)
    )

val_probs = np.asarray(predictions)
val_actual = y[val_idx].astype(int)

# 5. VALIDATION THRESHOLD ANALYSIS
print("\nCALCULATING THRESHOLD METRICS")

rows = []

thresholds = np.linspace(0.30, 0.90, 121)

for threshold in thresholds:
    predicted = (val_probs >= threshold).astype(int)

    tp = int(np.sum((val_actual == 1) & (predicted == 1)))
    fp = int(np.sum((val_actual == 0) & (predicted == 1)))
    fn = int(np.sum((val_actual == 1) & (predicted == 0)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    rows.append({
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "predicted_seizures": int(predicted.sum())
    })

results = pd.DataFrame(rows)

os.makedirs(RESULT_DIR, exist_ok=True)

output_path = os.path.join(
    RESULT_DIR,
    "neuroai_v3_validation_thresholds.csv"
)

results.to_csv(output_path, index=False)

# 6. SAVE VALIDATION PREDICTIONS
prediction_output = pd.DataFrame({
    "dataset_index": val_idx,
    "actual_label": val_actual,
    "predicted_probability": val_probs
})

prediction_path = os.path.join(
    RESULT_DIR,
    "neuroai_v3_validation_predictions.csv"
)

prediction_output.to_csv(prediction_path, index=False)

# 7. DISPLAY BEST THRESHOLDS
print("\nTOP 10 V3 VALIDATION THRESHOLDS")
print(
    results.sort_values(
        "f1_score",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nVALIDATION CLASS COUNTS")
print("Actual seizures:", int(np.sum(val_actual == 1)))
print("Actual non-seizures:", int(np.sum(val_actual == 0)))

print("\nSAVED FILES:")
print(output_path)
print(prediction_path)

print("\nV3 VALIDATION THRESHOLD ANALYSIS COMPLETED")
