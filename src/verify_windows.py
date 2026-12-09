import numpy as np

X = np.load("data/processed/X_windows.npy")
y = np.load("data/processed/y_windows.npy")

print("WINDOW DATASET VERIFICATION")
print("----------------------------")

print("EEG windows shape:", X.shape)
print("Labels shape:", y.shape)

print("Total windows:", len(X))
print("Seizure windows:", np.sum(y == 1))
print("Non-seizure windows:", np.sum(y == 0))

print("Channels per window:", X.shape[1])
print("Samples per window:", X.shape[2])