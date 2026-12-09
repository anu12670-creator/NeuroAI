
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# ==================================================
# 1. SETTINGS
# ==================================================

DATA_DIR = "data/processed/expanded_dataset_v3"
MODEL_PATH = "models/neuroai_v4_best.keras"
NORM_PATH = "models/neuroai_v4_normalization.npz"
RESULT_DIR = "results"

BATCH_SIZE = 64

os.makedirs(RESULT_DIR, exist_ok=True)

# ==================================================
# 2. LOAD DATA
# ==================================================

print("\nLOADING DATASET")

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

val_idx = split["val_idx"]
test_idx = split["test_idx"]

print("Validation windows:", len(val_idx))
print("Test windows:", len(test_idx))

print("Validation patients:", np.unique(patients[val_idx]))
print("Test patients:", np.unique(patients[test_idx]))

# ==================================================
# 3. LOAD NORMALIZATION AND MODEL
# ==================================================

print("\nLOADING V4 NORMALIZATION")

norm = np.load(NORM_PATH)

mean = norm["mean"].astype(np.float32)
std = norm["std"].astype(np.float32)

print("\nLOADING V4 MODEL")

model = tf.keras.models.load_model(MODEL_PATH)

if model.input_shape != (None, 2560, 22):
    raise ValueError("Unexpected model input shape")

print("V4 model loaded successfully")

# ==================================================
# 4. PREDICTION FUNCTION
# ==================================================

def generate_predictions(indices, split_name):

    all_probs = []

    print("\nGENERATING", split_name, "PREDICTIONS")

    for start in range(0, len(indices), BATCH_SIZE):

        batch_ids = indices[start:start + BATCH_SIZE]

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
            split_name,
            "processed:",
            min(start + BATCH_SIZE, len(indices)),
            "/",
            len(indices)
        )

    return np.asarray(all_probs)


# ==================================================
# 5. VALIDATION PREDICTIONS
# ==================================================

val_probs = generate_predictions(
    val_idx,
    "VALIDATION"
)

val_actual = y[val_idx].astype(int)

# Select threshold using validation data only.

precision_curve, recall_curve, thresholds = (
    precision_recall_curve(
        val_actual,
        val_probs
    )
)

if len(thresholds) == 0:
    raise ValueError("Unable to calculate validation thresholds.")

f1_values = (
    2 * precision_curve[:-1] * recall_curve[:-1]
    /
    np.maximum(
        precision_curve[:-1] + recall_curve[:-1],
        1e-12
    )
)

best_position = int(np.argmax(f1_values))
BEST_THRESHOLD = float(thresholds[best_position])

print("\nVALIDATION THRESHOLD SELECTION")
print("Selected threshold:", round(BEST_THRESHOLD, 4))
print("Best validation F1:", round(float(f1_values[best_position]), 4))

# ==================================================
# 6. VALIDATION METRICS
# ==================================================

val_predicted = (
    val_probs >= BEST_THRESHOLD
).astype(int)

val_precision = precision_score(
    val_actual,
    val_predicted,
    zero_division=0
)

val_recall = recall_score(
    val_actual,
    val_predicted,
    zero_division=0
)

val_f1 = f1_score(
    val_actual,
    val_predicted,
    zero_division=0
)

val_pr_auc = average_precision_score(
    val_actual,
    val_probs
)

print("\nV4 VALIDATION RESULTS")
print("Precision:", round(val_precision, 4))
print("Recall:", round(val_recall, 4))
print("F1:", round(val_f1, 4))
print("PR-AUC:", round(val_pr_auc, 4))
print("Confusion matrix:")
print(confusion_matrix(val_actual, val_predicted))

# ==================================================
# 7. TEST PREDICTIONS
# ==================================================

test_probs = generate_predictions(
    test_idx,
    "TEST"
)

test_actual = y[test_idx].astype(int)

# Fixed threshold from validation.
# Never select a threshold using test labels.

test_predicted = (
    test_probs >= BEST_THRESHOLD
).astype(int)

# ==================================================
# 8. TEST METRICS
# ==================================================

test_precision = precision_score(
    test_actual,
    test_predicted,
    zero_division=0
)

test_recall = recall_score(
    test_actual,
    test_predicted,
    zero_division=0
)

test_f1 = f1_score(
    test_actual,
    test_predicted,
    zero_division=0
)

test_pr_auc = average_precision_score(
    test_actual,
    test_probs
)

cm = confusion_matrix(
    test_actual,
    test_predicted,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

print("\n" + "=" * 50)
print("NEUROAI V4 TEST RESULTS")
print("=" * 50)

print("Validation-selected threshold:", round(BEST_THRESHOLD, 4))
print("Precision:", round(test_precision, 4))
print("Recall:", round(test_recall, 4))
print("F1-score:", round(test_f1, 4))
print("PR-AUC:", round(test_pr_auc, 4))

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        test_actual,
        test_predicted,
        target_names=["Non-Seizure", "Seizure"],
        zero_division=0
    )
)

# ==================================================
# 9. SAVE TEST PREDICTIONS
# ==================================================

prediction_output = pd.DataFrame({

    "dataset_index": test_idx,
    "patient": patients[test_idx],
    "recording": recordings[test_idx],
    "actual_label": test_actual,
    "predicted_probability": test_probs,
    "predicted_label": test_predicted

})

prediction_path = os.path.join(
    RESULT_DIR,
    "neuroai_v4_test_predictions.csv"
)

prediction_output.to_csv(
    prediction_path,
    index=False
)

# ==================================================
# 10. SAVE VALIDATION PREDICTIONS
# ==================================================

val_output = pd.DataFrame({

    "dataset_index": val_idx,
    "patient": patients[val_idx],
    "recording": recordings[val_idx],
    "actual_label": val_actual,
    "predicted_probability": val_probs,
    "predicted_label": val_predicted

})

val_path = os.path.join(
    RESULT_DIR,
    "neuroai_v4_validation_predictions.csv"
)

val_output.to_csv(
    val_path,
    index=False
)

# ==================================================
# 11. SAVE METRICS
# ==================================================

metrics_output = pd.DataFrame([{

    "validation_selected_threshold": BEST_THRESHOLD,

    "validation_precision": val_precision,
    "validation_recall": val_recall,
    "validation_f1": val_f1,
    "validation_pr_auc": val_pr_auc,

    "test_precision": test_precision,
    "test_recall": test_recall,
    "test_f1": test_f1,
    "test_pr_auc": test_pr_auc,

    "true_positives": int(tp),
    "false_positives": int(fp),
    "true_negatives": int(tn),
    "false_negatives": int(fn)

}])

metrics_path = os.path.join(
    RESULT_DIR,
    "neuroai_v4_evaluation_metrics.csv"
)

metrics_output.to_csv(
    metrics_path,
    index=False
)

# ==================================================
# 12. COMPLETION
# ==================================================

print("\nSAVED FILES")
print(prediction_path)
print(val_path)
print(metrics_path)

print("\nV4 EVALUATION COMPLETED")
print("Threshold was selected using validation data only.")
print("Test data was not used for threshold selection.")
