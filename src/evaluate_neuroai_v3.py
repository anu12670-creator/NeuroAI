
import os
import numpy as np
import pandas as pd
from scipy.signal import welch

DATA_DIR = "data/processed/expanded_dataset_v3"
RESULT_DIR = "results"

print("Loading dataset and prediction results...")

X = np.load(os.path.join(DATA_DIR, "X.npy"), mmap_mode="r")
y = np.load(os.path.join(DATA_DIR, "y.npy"))
patients = np.load(os.path.join(DATA_DIR, "patients.npy"))

split = np.load(
    os.path.join(DATA_DIR, "patient_split_indices.npz")
)
test_idx = split["test_idx"]

pred = pd.read_csv(
    os.path.join(RESULT_DIR, "neuroai_v3_test_predictions.csv")
)

if len(pred) != len(test_idx):
    raise ValueError(
        f"Prediction rows ({len(pred)}) do not match "
        f"test indices ({len(test_idx)})."
    )

# Reconstruct the original test-window indices.
pred["dataset_index"] = test_idx

fp = pred[
    (pred["patient"] == "chb05") &
    (pred["actual_label"] == 0) &
    (pred["predicted_label"] == 1)
]

correct = pred[
    (pred["patient"] == "chb05") &
    (pred["actual_label"] == 0) &
    (pred["predicted_label"] == 0)
]

train_patients = [
    "chb01", "chb02", "chb04", "chb06",
    "chb07", "chb09", "chb10"
]

train_idx = split["train_idx"]

train_indices = train_idx[
    np.isin(patients[train_idx], train_patients) &
    (y[train_idx] == 0)
]

rng = np.random.default_rng(42)

def sample_indices(indices, count=200):
    indices = np.asarray(indices, dtype=int)
    if len(indices) > count:
        return rng.choice(indices, count, replace=False)
    return indices

groups = {
    "CHB05_false_positives":
        sample_indices(fp["dataset_index"].to_numpy()),
    "CHB05_correct_nonseizure":
        sample_indices(correct["dataset_index"].to_numpy()),
    "Training_nonseizure":
        sample_indices(train_indices)
}

bands = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 45)
}

rows = []

print("\nSelected windows:")
for name, indices in groups.items():
    print(name, ":", len(indices))

print("\nStarting channel-wise frequency analysis...")

for group_name, indices in groups.items():

    print("\nProcessing:", group_name)

    for channel in range(X.shape[1]):

        band_values = {
            name: [] for name in bands
        }

        for idx in indices:

            signal = np.asarray(
                X[idx, channel],
                dtype=np.float64
            )

            frequencies, psd = welch(
                signal,
                fs=256,
                nperseg=1024
            )

            total_power = np.trapezoid(
                psd, frequencies
            )

            if total_power <= 0:
                continue

            for band_name, (low, high) in bands.items():

                mask = (
                    (frequencies >= low) &
                    (frequencies < high)
                )

                if np.any(mask):

                    power = np.trapezoid(
                        psd[mask],
                        frequencies[mask]
                    )

                    band_values[band_name].append(
                        (power / total_power) * 100
                    )

        for band_name, values in band_values.items():

            rows.append({
                "group": group_name,
                "channel_index": channel,
                "frequency_band": band_name,
                "median_relative_power_percent":
                    float(np.median(values))
                    if values else np.nan
            })

output = pd.DataFrame(rows)

os.makedirs(RESULT_DIR, exist_ok=True)

output_path = os.path.join(
    RESULT_DIR,
    "channel_frequency_comparison.csv"
)

output.to_csv(output_path, index=False)

print("\nCHANNEL FREQUENCY ANALYSIS COMPLETED")
print("Saved:", output_path)
print("\nFirst 20 results:")
print(output.head(20).to_string(index=False))
