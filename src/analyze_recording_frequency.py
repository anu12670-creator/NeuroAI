
import os
import numpy as np
import pandas as pd
from scipy.signal import welch

BASE = "data/processed/expanded_dataset_v3"
RESULTS = "results"

print("Loading NeuroAI data...")

X = np.load(os.path.join(BASE, "X.npy"), mmap_mode="r")
y = np.load(os.path.join(BASE, "y.npy"))
patients = np.load(os.path.join(BASE, "patients.npy"))
recordings = np.load(os.path.join(BASE, "recordings.npy"))

split = np.load(
    os.path.join(BASE, "patient_split_indices.npz")
)

test_idx = split["test_idx"]

pred = pd.read_csv(
    os.path.join(RESULTS, "neuroai_v3_test_predictions.csv")
)

if len(pred) != len(test_idx):
    raise ValueError("Prediction count does not match test indices.")

pred["dataset_index"] = test_idx

# CHB05 false-positive windows
fp = pred[
    (pred["patient"] == "chb05") &
    (pred["actual_label"] == 0) &
    (pred["predicted_label"] == 1)
].copy()

# CHB05 correctly classified non-seizure windows
correct = pred[
    (pred["patient"] == "chb05") &
    (pred["actual_label"] == 0) &
    (pred["predicted_label"] == 0)
].copy()

bands = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 45)
}

def calculate_band_power(idx):
    window = np.asarray(X[idx], dtype=np.float64)

    values = {name: [] for name in bands}

    for channel in range(window.shape[0]):

        frequencies, psd = welch(
            window[channel],
            fs=256,
            nperseg=1024
        )

        total_power = np.trapezoid(psd, frequencies)

        if total_power <= 0:
            continue

        for name, (low, high) in bands.items():

            mask = (
                (frequencies >= low) &
                (frequencies < high)
            )

            if np.any(mask):
                power = np.trapezoid(
                    psd[mask],
                    frequencies[mask]
                )

                values[name].append(
                    (power / total_power) * 100
                )

    return {
        name: float(np.median(v)) if v else np.nan
        for name, v in values.items()
    }


rows = []

for group_name, frame in [
    ("False_positive", fp),
    ("Correct_nonseizure", correct)
]:

    print("\nProcessing:", group_name)

    for idx in frame["dataset_index"].to_numpy():

        result = calculate_band_power(int(idx))

        rows.append({
            "group": group_name,
            "dataset_index": int(idx),
            "recording": str(recordings[idx]),
            **result
        })

window_results = pd.DataFrame(rows)

window_path = os.path.join(
    RESULTS,
    "recording_frequency_windows.csv"
)

window_results.to_csv(window_path, index=False)

summary = (
    window_results
    .groupby(["recording", "group"])
    [list(bands.keys())]
    .median()
    .reset_index()
)

summary_path = os.path.join(
    RESULTS,
    "recording_frequency_summary.csv"
)

summary.to_csv(summary_path, index=False)

print("\nRECORDING-LEVEL FREQUENCY ANALYSIS COMPLETED")
print("Saved:", window_path)
print("Saved:", summary_path)
print("\nRecording summary:")
print(summary.to_string(index=False))
