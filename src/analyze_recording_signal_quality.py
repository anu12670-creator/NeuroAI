
import os
import numpy as np
import pandas as pd

BASE = "data/processed/expanded_dataset_v3"
RESULTS = "results"

print("Loading NeuroAI dataset...")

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

groups = {
    "False_positive": pred[
        (pred["patient"] == "chb05") &
        (pred["actual_label"] == 0) &
        (pred["predicted_label"] == 1)
    ],
    "Correct_nonseizure": pred[
        (pred["patient"] == "chb05") &
        (pred["actual_label"] == 0) &
        (pred["predicted_label"] == 0)
    ]
}

rng = np.random.default_rng(42)

rows = []

for group_name, frame in groups.items():

    indices = frame["dataset_index"].to_numpy()

    if len(indices) > 200:
        indices = rng.choice(indices, 200, replace=False)

    print("\nProcessing:", group_name)
    print("Windows:", len(indices))

    for idx in indices:

        signal = np.asarray(
            X[int(idx)],
            dtype=np.float64
        )

        channel_amplitudes = []
        channel_stds = []
        channel_outliers = []

        for channel in signal:

            median = np.median(channel)
            centered = channel - median

            amplitude = np.percentile(
                np.abs(centered), 95
            )

            std = np.std(channel)

            channel_mad = np.median(
                np.abs(centered)
            )

            robust_sigma = 1.4826 * channel_mad

            if robust_sigma > 0:
                outlier_percent = (
                    np.sum(
                        np.abs(centered) > 5 * robust_sigma
                    ) / len(channel)
                ) * 100
            else:
                outlier_percent = 0.0

            channel_amplitudes.append(amplitude)
            channel_stds.append(std)
            channel_outliers.append(outlier_percent)

        rows.append({
            "group": group_name,
            "dataset_index": int(idx),
            "recording": str(recordings[int(idx)]),
            "median_channel_amplitude": float(
                np.median(channel_amplitudes)
            ),
            "median_channel_std": float(
                np.median(channel_stds)
            ),
            "median_channel_outlier_percent": float(
                np.median(channel_outliers)
            )
        })

window_results = pd.DataFrame(rows)

window_path = os.path.join(
    RESULTS,
    "recording_signal_quality_windows.csv"
)

window_results.to_csv(window_path, index=False)

summary = (
    window_results
    .groupby(["recording", "group"])
    [
        [
            "median_channel_amplitude",
            "median_channel_std",
            "median_channel_outlier_percent"
        ]
    ]
    .median()
    .reset_index()
)

summary_path = os.path.join(
    RESULTS,
    "recording_signal_quality_summary.csv"
)

summary.to_csv(summary_path, index=False)

print("\nRECORDING SIGNAL QUALITY ANALYSIS COMPLETED")
print("Saved:", window_path)
print("Saved:", summary_path)
print("\nSummary:")
print(summary.to_string(index=False))
