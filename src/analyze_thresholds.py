
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import precision_score, recall_score, f1_score

# 1. CONFIGURATION
DATA_DIR = "data/processed/expanded_dataset_v2/"
MODEL_PATH = "models/neuroai_best.keras"
BATCH_SIZE = 32

# 2. LOAD DATA
print("Loading validation data...")

X = np.load(DATA_DIR + "X.npy", mmap_mode="r")
y = np.load(DATA_DIR + "y.npy")

split = np.load(DATA_DIR + "patient_split_indices.npz")
val_idx = split["val_idx"]

patients = np.load(DATA_DIR + "patients.npy", allow_pickle=True)

norm = np.load("models/neuroai_normalization.npz")
mean = norm["mean"].astype(np.float32)
std = norm["std"].astype(np.float32)

print("Validation patients:", np.unique(patients[val_idx]))
print("Validation windows:", len(val_idx))

# 3. LOAD TRAINED MODEL
print("Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)

# 4. VALIDATION PREDICTIONS
predictions = []

for start in range(0, len(val_idx), BATCH_SIZE):
    batch_ids = val_idx[start:start + BATCH_SIZE]

    batch = np.asarray(X[batch_ids], dtype=np.float32)
    batch = np.transpose(batch, (0, 2, 1))

    batch = (
        batch - mean.reshape(1, 1, 23)
    ) / std.reshape(1, 1, 23)

    probs = model.predict(batch, verbose=0)
    predictions.extend(probs.flatten())

    print("Processed:", min(start + BATCH_SIZE, len(val_idx)),
          "/", len(val_idx))

val_probs = np.array(predictions)
val_actual = y[val_idx]

# 5. TEST DIFFERENT THRESHOLDS ON VALIDATION ONLY
print("\nVALIDATION THRESHOLD ANALYSIS")

results = []

thresholds = np.linspace(0.01, 0.99, 199)

for threshold in thresholds:
    val_pred = (val_probs >= threshold).astype(int)

    precision = precision_score(
        val_actual, val_pred, zero_division=0
    )

    recall = recall_score(
        val_actual, val_pred, zero_division=0
    )

    f1 = f1_score(
        val_actual, val_pred, zero_division=0
    )

    results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "predicted_seizures": int(val_pred.sum())
    })

# 6. SAVE RESULTS
os.makedirs("results", exist_ok=True)

df = pd.DataFrame(results)
df.to_csv("results/validation_threshold_analysis.csv", index=False)

# 7. DISPLAY BEST THRESHOLDS
print("\nTOP 10 THRESHOLDS BY F1 SCORE")

print(
    df.sort_values("f1_score", ascending=False)
    .head(10)
    .to_string(index=False)
)

print("\nTOP 10 THRESHOLDS BY PRECISION")

print(
    df.sort_values("precision", ascending=False)
    .head(10)
    .to_string(index=False)
)

print("\nResults saved to:")
print("results/validation_threshold_analysis.csv")

print("\nVALIDATION ANALYSIS COMPLETED")
