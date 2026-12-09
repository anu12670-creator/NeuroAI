import numpy as np
import pandas as pd

from pathlib import Path

DATA_PATH = Path("data/processed/expanded_dataset_v3")
X = np.load(DATA_PATH / "X.npy", mmap_mode="r")
y = np.load(DATA_PATH / "y.npy")
patients = np.load(DATA_PATH / "patients.npy")

channel_names = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ", "P7-T7", "T7-FT9",
    "FT9-FT10", "FT10-T8"
]

rng = np.random.default_rng(42)
results = []

for patient in ["chb05", "chb08"]:
    indices = np.where((patients == patient) & (y == 0))[0]

    if len(indices) == 0:
        raise ValueError(f"No non-seizure windows found for {patient}")

    sample = rng.choice(
        indices,
        size=min(300, len(indices)),
        replace=False
    )

    channel_std = np.std(X[sample], axis=2)
    median_std = np.median(channel_std, axis=0)

    results.append(median_std)

comparison = pd.DataFrame({
    "channel": channel_names,
    "chb05_median_std": results[0],
    "chb08_median_std": results[1]
})

comparison["CHB05_to_CHB08_ratio"] = (
    comparison["chb05_median_std"] /
    (comparison["chb08_median_std"] + 1e-12)
)

comparison.to_csv(
    "results/patient_channel_variability.csv",
    index=False
)

print("\nCHANNEL-WISE NORMAL EEG VARIABILITY")
print(comparison.round(6).to_string(index=False))

print("\nSaved: results/patient_channel_variability.csv")