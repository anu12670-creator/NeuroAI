
import os
import numpy as np
import pandas as pd
from scipy.signal import welch

DATA_DIR = "data/processed/expanded_dataset_v3"
RESULT_DIR = "results"

SAMPLE_SIZE = 200
FS = 256
RANDOM_SEED = 42

BANDS = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 45)
}

print("Loading NeuroAI V3 data...")

X = np.load(
    os.path.join(DATA_DIR, "X.npy"),
    mmap_mode="r"
)

y = np.load(
    os.path.join(DATA_DIR, "y.npy"),
    mmap_mode="r"
)

patients = np.load(
    os.path.join(DATA_DIR, "patients.npy")
).astype(str)

split = np.load(
    os.path.join(DATA_DIR, "patient_split_indices.npz")
)

df = pd.read_csv(
    os.path.join(RESULT_DIR, "neuroai_v3_test_predictions.csv")
)

test_idx = split["test_idx"]

if len(df) != len(test_idx):
    raise ValueError("Test prediction count mismatch.")

df["dataset_index"] = test_idx
df["patient"] = patients[test_idx]

rng = np.random.default_rng(RANDOM_SEED)

groups = {
    "CHB05_false_positives": df.loc[
        (df["patient"] == "chb05") &
        (df["actual_label"] == 0) &
        (df["predicted_label"] == 1),
        "dataset_index"
    ].to_numpy(dtype=int),

    "CHB05_correct_nonseizure": df.loc[
        (df["patient"] == "chb05") &
        (df["actual_label"] == 0) &
        (df["predicted_label"] == 0),
        "dataset_index"
    ].to_numpy(dtype=int),

    "Training_nonseizure": split["train_idx"][
        (y[split["train_idx"]] == 0) &
        np.isin(
            patients[split["train_idx"]],
            ["chb01", "chb02", "chb04", "chb06",
             "chb07", "chb09", "chb10"]
        )
    ]
}

print("\nGROUP SIZES")

for name, indices in groups.items():
    print(name, ":", len(indices))

results = []

for group_name, indices in groups.items():

    if len(indices) == 0:
        print("Skipping empty group:", group_name)
        continue

    selected = rng.choice(
        indices,
        size=min(SAMPLE_SIZE, len(indices)),
        replace=False
    )

    print("\nAnalyzing:", group_name)
    print("Sampled windows:", len(selected))

    signals = np.asarray(
        X[selected],
        dtype=np.float64
    )

    if not np.isfinite(signals).all():
        raise ValueError("Non-finite EEG values found.")

    frequencies, psd = welch(
        signals,
        fs=FS,
        nperseg=1024,
        axis=-1
    )

    total_mask = (
        (frequencies >= 0.5) &
        (frequencies <= 45)
    )

    total_power = np.trapezoid(
        psd[:, :, total_mask],
        frequencies[total_mask],
        axis=-1
    )

    for band_name, (low, high) in BANDS.items():

        mask = (
            (frequencies >= low) &
            (frequencies < high)
        )

        band_power = np.trapezoid(
            psd[:, :, mask],
            frequencies[mask],
            axis=-1
        )

        relative_power = (
            band_power / (total_power + 1e-20)
        ) * 100

        results.append({
            "group": group_name,
            "frequency_band": band_name,
            "median_absolute_power": float(
                np.median(band_power)
            ),
            "median_relative_power_percent": float(
                np.median(relative_power)
            ),
            "sampled_windows": len(selected)
        })

result = pd.DataFrame(results)

os.makedirs(RESULT_DIR, exist_ok=True)

output_path = os.path.join(
    RESULT_DIR,
    "eeg_frequency_comparison.csv"
)

result.to_csv(output_path, index=False)

print("\nFREQUENCY BAND COMPARISON")

print(
    result.pivot(
        index="frequency_band",
        columns="group",
        values="median_relative_power_percent"
    ).round(3).to_string()
)

print("\nFREQUENCY ANALYSIS COMPLETED")
print("Saved:", output_path)
