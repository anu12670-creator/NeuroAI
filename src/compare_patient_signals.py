
import numpy as np
import pandas as pd
import os

DATA_DIR = "data/processed/expanded_dataset_v2/"
OUTPUT_FILE = "results/patient_signal_comparison.csv"

print("Loading EEG dataset...")

X = np.load(DATA_DIR + "X.npy", mmap_mode="r")
y = np.load(DATA_DIR + "y.npy")
patients = np.load(DATA_DIR + "patients.npy", allow_pickle=True)

rng = np.random.default_rng(42)
results = []

print("\nPATIENT EEG SIGNAL COMPARISON")
print("-" * 85)
print(f"{'Patient':<12}{'Windows':<12}{'Sampled':<12}{'Median Amplitude':<22}{'Median STD':<15}")
print("-" * 85)

for patient in np.unique(patients):

    idx = np.where((patients == patient) & (y == 0))[0]

    if len(idx) == 0:
        continue

    sample_size = min(200, len(idx))
    sample_idx = np.sort(
        rng.choice(idx, size=sample_size, replace=False)
    )

    signal = np.asarray(X[sample_idx], dtype=np.float32)

    median_amplitude = float(np.median(np.abs(signal)))
    median_std = float(np.median(np.std(signal, axis=2)))
    percentile_95 = float(np.percentile(np.abs(signal), 95))

    results.append({
        "patient": str(patient),
        "non_seizure_windows": len(idx),
        "sampled_windows": sample_size,
        "median_amplitude": median_amplitude,
        "median_std": median_std,
        "amplitude_95th_percentile": percentile_95
    })

    print(
        f"{str(patient):<12}"
        f"{len(idx):<12}"
        f"{sample_size:<12}"
        f"{median_amplitude:<22.6f}"
        f"{median_std:<15.6f}"
    )

os.makedirs("results", exist_ok=True)

df = pd.DataFrame(results)
df.to_csv(OUTPUT_FILE, index=False)

print("-" * 85)
print("\nDetailed results saved to:", OUTPUT_FILE)
print("PATIENT SIGNAL COMPARISON COMPLETED")
