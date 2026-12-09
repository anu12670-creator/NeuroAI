
import numpy as np
from sklearn.model_selection import train_test_split
import os

# Load EEG dataset
X = np.load("data/processed/X_windows.npy")
y = np.load("data/processed/y_windows.npy")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Create normalized arrays
X_train_normalized = np.zeros_like(X_train, dtype=np.float32)
X_test_normalized = np.zeros_like(X_test, dtype=np.float32)

# Normalize each EEG channel
for i in range(X.shape[1]):

    # Calculate mean and standard deviation from training data only
    mean = X_train[:, i, :].mean()
    std = X_train[:, i, :].std()

    if std == 0:
        std = 1.0

    # Apply training statistics to both datasets
    X_train_normalized[:, i, :] = (
        X_train[:, i, :] - mean
    ) / std

    X_test_normalized[:, i, :] = (
        X_test[:, i, :] - mean
    ) / std

# Save datasets
os.makedirs("data/processed", exist_ok=True)

np.save("data/processed/X_train.npy", X_train_normalized)
np.save("data/processed/X_test.npy", X_test_normalized)
np.save("data/processed/y_train.npy", y_train)
np.save("data/processed/y_test.npy", y_test)

print("EEG normalization completed!")
print("Training data:", X_train_normalized.shape)
print("Testing data:", X_test_normalized.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)
