
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

DATA_DIR = "data/processed/expanded_dataset_v3"
MODEL_PATH = "models/neuroai_v3_best.keras"
NORM_PATH = "models/neuroai_v3_normalization.npz"
RESULT_DIR = "results"

THRESHOLD = 0.470
BATCH_SIZE = 64

print("\nLOADING V3 TEST DATA")

X = np.load(
    os.path.join(DATA_DIR, "X.npy"),
    mmap_mode="r"
)

y = np.load(os.path.join(DATA_DIR, "y.npy"))
patients = np.load(os.path.join(DATA_DIR, "patients.npy"))
recordings = np.load(os.path.join(DATA_DIR, "recordings.npy"))

split = np.load(
    os.path.join(DATA_DIR, "patient_split_indices.npz")
)

test_idx = split["test_idx"]

print("Test windows:", len(test_idx))
print("Test patients:", np.unique(patients[test_idx]))

print("\nLOADING NORMALIZATION")

norm = np.load(NORM_PATH)
mean = norm["mean"].astype(np.float32)
std = norm["std"].astype(np.float32)

print("\nLOADING V3 MODEL")

model = tf.keras.models.load_model(MODEL_PATH)

if model.input_shape != (None, 2560, 22):
    raise ValueError("Unexpected model input shape")

print("Model loaded successfully")

print("\nGENERATING TEST PREDICTIONS")

all_probs = []

for start in range(0, len(test_idx), BATCH_SIZE):

    batch_ids = test_idx[start:start + BATCH_SIZE]

    batch = np.asarray(
        X[batch_ids],
        dtype=np.float32
    )

    batch = np.transpose(batch, (0, 2, 1))

    batch = (
        batch - mean.reshape(1, 1, 22)
    ) / std.reshape(1, 1, 22)

    probs = model.predict(
        batch,
        verbose=0
    ).reshape(-1)

    all_probs.extend(probs)

    print(
        "Processed:",
        min(start + BATCH_SIZE, len(test_idx)),
        "/",
        len(test_idx)
    )

probabilities = np.asarray(all_probs)

actual = y[test_idx].astype(int)
predicted = (probabilities >= THRESHOLD).astype(int)

print("\nV3 FINAL TEST RESULTS")
print("Threshold:", THRESHOLD)

precision = precision_score(
    actual, predicted, zero_division=0
)

recall = recall_score(
    actual, predicted, zero_division=0
)

f1 = f1_score(
    actual, predicted, zero_division=0
)

pr_auc = average_precision_score(
    actual, probabilities
)

print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))
print("PR-AUC:", round(pr_auc, 4))

print("\nCONFUSION MATRIX")
print(confusion_matrix(actual, predicted))

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        actual,
        predicted,
        target_names=["Non-Seizure", "Seizure"],
        zero_division=0
    )
)

prediction_output = pd.DataFrame({
    "dataset_index": test_idx,
    "patient": patients[test_idx],
    "recording": recordings[test_idx],
    "actual_label": actual,
    "predicted_probability": probabilities,
    "predicted_label": predicted
})

os.makedirs(RESULT_DIR, exist_ok=True)

prediction_path = os.path.join(
    RESULT_DIR,
    "neuroai_v3_test_predictions_threshold_047.csv"
)

prediction_output.to_csv(
    prediction_path,
    index=False
)

metrics_output = pd.DataFrame([{
    "threshold": THRESHOLD,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "pr_auc": pr_auc,
    "true_positives": int(np.sum((actual == 1) & (predicted == 1))),
    "false_positives": int(np.sum((actual == 0) & (predicted == 1))),
    "true_negatives": int(np.sum((actual == 0) & (predicted == 0))),
    "false_negatives": int(np.sum((actual == 1) & (predicted == 0)))
}])

metrics_path = os.path.join(
    RESULT_DIR,
    "neuroai_v3_final_test_metrics.csv"
)

metrics_output.to_csv(
    metrics_path,
    index=False
)

print("\nSAVED FILES")
print(prediction_path)
print(metrics_path)

print("\nV3 FINAL TEST EVALUATION COMPLETED")
