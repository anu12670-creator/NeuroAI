
import os
import numpy as np
import pandas as pd

DATA_DIR = "data/processed/expanded_dataset_v2/"
RESULTS_DIR = "results"
SAMPLES_PER_PATIENT = 200
RANDOM_SEED = 42

print("Loading NeuroAI dataset...")

X = np.load(DATA_DIR + "X.npy", mmap_mode="r")
y = np.load(DATA_DIR + "y.npy")
patients = np.load(DATA_DIR + "patients.npy", allow_pickle=True)

os.makedirs(RESULTS_DIR, exist_ok=True)

rng = np.random.default_rng(RANDOM_SEED)
channel_rows = []

print("\nANALYSING ALL 23 EEG CHANNELS")
print("Using non-seizure windows only.")
print("-" * 60)

for patient in np.unique(patients):

    patient_indices = np.where(
        (patients == patient) & (y == 0)
    )[0]

    if len(patient_indices) == 0:
        continue

    sample_size = min(SAMPLES_PER_PATIENT, len(patient_indices))

    selected = rng.choice(
        patient_indices,
        size=sample_size,
        replace=False
    )

    signals = np.asarray(X[selected], dtype=np.float32)

    print(f"Analysing {patient}: {sample_size} windows")

    for channel_index in range(signals.shape[1]):

        channel_data = signals[:, channel_index, :]

        absolute_values = np.abs(channel_data)

        median_amplitude = float(np.median(absolute_values))
        amplitude_95 = float(np.percentile(absolute_values, 95))
        median_std = float(np.median(np.std(channel_data, axis=1)))
        flat_window_percent = float(
            np.mean(np.std(channel_data, axis=1) < 1e-8) * 100
        )

        non_finite_count = int(
            np.size(channel_data) - np.isfinite(channel_data).sum()
        )

        channel_rows.append({
            "patient": str(patient),
            "channel_number": channel_index + 1,
            "non_seizure_windows": len(patient_indices),
            "sampled_windows": sample_size,
            "median_amplitude": median_amplitude,
            "amplitude_95th_percentile": amplitude_95,
            "median_std": median_std,
            "flat_window_percent": flat_window_percent,
            "non_finite_values": non_finite_count
        })

channel_df = pd.DataFrame(channel_rows)

channel_file = os.path.join(
    RESULTS_DIR, "channel_wise_patient_analysis.csv"
)

channel_df.to_csv(channel_file, index=False)

print("\nALL-CHANNEL ANALYSIS COMPLETED")
print("Detailed report:", channel_file)

# Compare CHB05 with the training patients.
# CHB05 is held out and is not used to calculate the training reference.

training_patients = [
    "chb01", "chb02", "chb04",
    "chb06", "chb07", "chb09", "chb10"
]

training_data = channel_df[
    channel_df["patient"].isin(training_patients)
]

chb05_data = channel_df[
    channel_df["patient"] == "chb05"
]

if len(chb05_data) > 0 and len(training_data) > 0:

    reference = (
        training_data.groupby("channel_number")[
            ["median_amplitude", "median_std"]
        ]
        .median()
        .reset_index()
    )

    comparison = chb05_data.merge(
        reference,
        on="channel_number",
        suffixes=("_chb05", "_training")
    )

    comparison["amplitude_ratio"] = (
        comparison["median_amplitude_chb05"]
        / comparison["median_amplitude_training"].clip(lower=1e-12)
    )

    comparison["std_ratio"] = (
        comparison["median_std_chb05"]
        / comparison["median_std_training"].clip(lower=1e-12)
    )

    comparison_file = os.path.join(
        RESULTS_DIR, "chb05_vs_training_channels.csv"
    )

    comparison.to_csv(comparison_file, index=False)

    print("\nCHB05 VS TRAINING PATIENTS")
    print("-" * 75)
    print(
        comparison[
            [
                "channel_number",
                "median_amplitude_chb05",
                "median_amplitude_training",
                "amplitude_ratio",
                "median_std_chb05",
                "median_std_training",
                "std_ratio"
            ]
        ].round(6).to_string(index=False)
    )

    print("\nComparison report:", comparison_file)

else:
    print("\nCHB05 or training patient data not found.")

print("\nNEUROAI CHANNEL DIAGNOSTICS FINISHED")
