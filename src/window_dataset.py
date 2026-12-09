
import numpy as np

# Load combined dataset
X = np.load("data/processed/X.npy")
y = np.load("data/processed/y.npy")

# Settings
sfreq = 256
window_seconds = 5

window_size = sfreq * window_seconds

X_windows = []
y_windows = []

# Divide EEG into 5-second windows
for start in range(0, X.shape[1], window_size):

    end = start + window_size

    if end > X.shape[1]:
        break

    eeg_window = X[:, start:end]
    labels = y[start:end]

    # Assign one label to each window
    window_label = int(np.mean(labels) >= 0.5)

    X_windows.append(eeg_window)
    y_windows.append(window_label)

# Convert to NumPy arrays
X_windows = np.array(X_windows)
y_windows = np.array(y_windows)

# Save segmented dataset
np.save("data/processed/X_windows.npy", X_windows)
np.save("data/processed/y_windows.npy", y_windows)

print("EEG WINDOW SEGMENTATION COMPLETED")
print("Window dataset shape:", X_windows.shape)
print("Window labels shape:", y_windows.shape)
print("Seizure windows:", np.sum(y_windows == 1))
print("Non-seizure windows:", np.sum(y_windows == 0))
