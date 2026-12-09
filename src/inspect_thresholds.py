import numpy as np
import tensorflow as tf
from sklearn.metrics import precision_score, recall_score, f1_score

DATA = "data/processed/expanded_dataset_v2/"

X = np.load(DATA + "X.npy", mmap_mode="r")
y = np.load(DATA + "y.npy")
split = np.load(DATA + "patient_split_indices.npz")
idx = split["val_idx"]

norm = np.load("models/neuroai_normalization.npz")
mean = norm["mean"].astype(np.float32)
std = norm["std"].astype(np.float32)

model = tf.keras.models.load_model("models/neuroai_best.keras")

probs = []

print("Predicting validation windows...")

for start in range(0, len(idx), 32):
    ids = idx[start:start + 32]
    batch = np.asarray(X[ids], dtype=np.float32)
    batch = np.transpose(batch, (0, 2, 1))
    batch = (batch - mean.reshape(1, 1, 23)) / std.reshape(1, 1, 23)
    probs.extend(model.predict(batch, verbose=0).flatten())

probs = np.array(probs)
actual = y[idx]

results = []

for threshold in np.arange(0.05, 1.00, 0.05):
    pred = (probs >= threshold).astype(int)

    precision = precision_score(actual, pred, zero_division=0)
    recall = recall_score(actual, pred, zero_division=0)
    f1 = f1_score(actual, pred, zero_division=0)

    results.append((threshold, precision, recall, f1))

print("\nVALIDATION THRESHOLD RESULTS")
print("Threshold  Precision  Recall  F1")

for row in results:
    print(f"{row[0]:.2f}       {row[1]:.4f}     {row[2]:.4f}  {row[3]:.4f}")

print("\nBest validation F1:")
print(max(results, key=lambda x: x[3]))

print("\nThreshold inspection completed.")