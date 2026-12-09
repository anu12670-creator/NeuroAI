
import os
import csv
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# =====================================
# 1. LOAD FILES
# =====================================

DATA_DIR = "data/processed/expanded_dataset_v2/"
MODEL_PATH = "models/neuroai_best.keras"
BATCH_SIZE = 32

print("\nNEUROAI FINAL EVALUATION")
print("=" * 50)

X = np.load(DATA_DIR + "X.npy", mmap_mode="r")
y = np.load(DATA_DIR + "y.npy")
patients = np.load(DATA_DIR + "patients.npy")

split = np.load(DATA_DIR + "patient_split_indices.npz")

val_idx = split["val_idx"]
test_idx = split["test_idx"]

norm = np.load("models/neuroai_normalization.npz")
mean = norm["mean"].astype(np.float32)
std = norm["std"].astype(np.float32)

model = tf.keras.models.load_model(MODEL_PATH)

print("Best model loaded successfully!")
print("Validation windows:", len(val_idx))
print("Test windows:", len(test_idx))

# =====================================
# 2. PREDICTION FUNCTION
# =====================================

def get_predictions(indices):

    predictions = []

    for start in range(0, len(indices), BATCH_SIZE):

        batch_ids = indices[start:start + BATCH_SIZE]

        batch = np.asarray(X[batch_ids], dtype=np.float32)

        # Convert (batch, 23, 2560)
        # to (batch, 2560, 23)
        batch = np.transpose(batch, (0, 2, 1))

        # Apply training normalization
        batch = (batch - mean.reshape(1, 1, 23)) / std.reshape(1, 1, 23)

        probs = model.predict(batch, verbose=0)

        predictions.extend(probs.flatten())

        print(
            "Processed:",
            min(start + BATCH_SIZE, len(indices)),
            "/",
            len(indices)
        )

    return np.array(predictions)


# =====================================
# 3. VALIDATION PREDICTIONS
# =====================================

print("\nPredicting validation data...")

val_probs = get_predictions(val_idx)
val_actual = y[val_idx]

if len(np.unique(val_actual)) != 2:
    raise ValueError("Validation data must contain both classes.")

# Select threshold using validation F1
thresholds = np.linspace(0.01, 0.99, 199)

best_threshold = 0.5
best_f1 = -1

for threshold in thresholds:

    val_pred = (val_probs >= threshold).astype(int)

    score = f1_score(
        val_actual,
        val_pred,
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

print("\nSelected threshold:", best_threshold)
print("Validation F1:", best_f1)

# =====================================
# 4. TEST ON UNSEEN PATIENTS
# =====================================

print("\nEvaluating unseen test patients...")

test_probs = get_predictions(test_idx)
test_actual = y[test_idx]

test_pred = (test_probs >= best_threshold).astype(int)

# =====================================
# 5. PERFORMANCE METRICS
# =====================================

accuracy = accuracy_score(test_actual, test_pred)

precision = precision_score(
    test_actual, test_pred, zero_division=0
)

recall = recall_score(
    test_actual, test_pred, zero_division=0
)

f1 = f1_score(
    test_actual, test_pred, zero_division=0
)

roc_auc = roc_auc_score(test_actual, test_probs)

pr_auc = average_precision_score(test_actual, test_probs)

cm = confusion_matrix(test_actual, test_pred, labels=[0, 1])

tn, fp, fn, tp = cm.ravel()

specificity = tn / (tn + fp) if (tn + fp) else 0

sensitivity = recall

# =====================================
# 6. DISPLAY RESULTS
# =====================================

print("\n" + "=" * 50)
print("FINAL TEST RESULTS")
print("=" * 50)

print("Test patients:", np.unique(patients[test_idx]))

print("Threshold:", best_threshold)
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Sensitivity / Recall:", round(sensitivity, 4))
print("Specificity:", round(specificity, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(pr_auc, 4))

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        test_actual,
        test_pred,
        target_names=["Non-Seizure", "Seizure"],
        zero_division=0
    )
)

# =====================================
# 7. PATIENT-WISE TEST RESULTS
# =====================================

print("\nPATIENT-WISE TEST RESULTS")

test_patients = patients[test_idx]

for patient in np.unique(test_patients):

    mask = test_patients == patient

    actual = test_actual[mask]
    predicted = test_pred[mask]

    print("\nPatient:", patient)
    print("Windows:", len(actual))
    print("Actual seizures:", int(actual.sum()))
    print("Predicted seizures:", int(predicted.sum()))
    print(
        "Recall:",
        round(recall_score(actual, predicted, zero_division=0), 4)
    )

# =====================================
# 8. SAVE TEST PREDICTIONS
# =====================================

os.makedirs("results", exist_ok=True)

with open("results/test_predictions.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "patient",
        "actual_label",
        "predicted_probability",
        "predicted_label"
    ])

    for i in range(len(test_idx)):

        writer.writerow([
            patients[test_idx[i]],
            int(test_actual[i]),
            float(test_probs[i]),
            int(test_pred[i])
        ])

print("\nPredictions saved to results/test_predictions.csv")

print("\nFINAL EVALUATION COMPLETED")
