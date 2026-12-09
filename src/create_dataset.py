
import numpy as np

# Load seizure EEG data
seizure_data = np.load(
    "data/processed/seizure_data.npy"
)

# Load non-seizure EEG data
normal_data = np.load(
    "data/processed/non_seizure_data.npy"
)

# Create labels
seizure_labels = np.ones(seizure_data.shape[1], dtype=int)
normal_labels = np.zeros(normal_data.shape[1], dtype=int)

# Combine EEG data
X = np.concatenate(
    (seizure_data, normal_data),
    axis=1
)

# Combine labels
y = np.concatenate(
    (seizure_labels, normal_labels)
)

# Save dataset
np.save("data/processed/X.npy", X)
np.save("data/processed/y.npy", y)

print("Dataset created successfully!")
print("EEG data shape:", X.shape)
print("Labels shape:", y.shape)
print("Seizure samples:", np.sum(y == 1))
print("Non-seizure samples:", np.sum(y == 0))
