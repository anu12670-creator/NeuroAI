
import numpy as np
import os

# Load EEG datasets
seizure_data = np.load("data/processed/seizure_data.npy")
non_seizure_data = np.load("data/processed/non_seizure_data.npy")

# Window settings
window_size = 2560  # 10 seconds at 256 Hz

# Function to divide EEG into windows
def create_windows(data):
    windows = []

    for start in range(0, data.shape[1] - window_size + 1, window_size):
        end = start + window_size
        windows.append(data[:, start:end])

    return np.array(windows)

# Create windows
seizure_windows = create_windows(seizure_data)
non_seizure_windows = create_windows(non_seizure_data)

# Create labels
X = np.concatenate((seizure_windows, non_seizure_windows), axis=0)

y = np.concatenate((
    np.ones(len(seizure_windows)),
    np.zeros(len(non_seizure_windows))
))

# Save datasets
np.save("data/processed/X_windows.npy", X)
np.save("data/processed/y_windows.npy", y)

print("Windowing completed successfully!")
print("Total windows:", len(X))
print("Seizure windows:", len(seizure_windows))
print("Non-seizure windows:", len(non_seizure_windows))
print("X shape:", X.shape)
print("y shape:", y.shape)
