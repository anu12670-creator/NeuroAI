
import os
import numpy as np
import pandas as pd

DATA_DIR = "data/processed/expanded_dataset_v3"
RESULT_DIR = "results"
SAMPLE_SIZE = 200
RANDOM_SEED = 42

print("Loading EEG data and V3 predictions...")

X = np.load(os.path.join(DATA_DIR, "X.npy"), mmap_mode="r")
patients = np.load(os.path.join(DATA_DIR, "patients.npy"))
split = np.load(os.path.join(DATA_DIR, "patient_split_indices.npz"))

df = pd.read_csv(
    os.path.join(RESULT_DIR, "neuroai_v3_test_predictions.csv")
)

test_idx = split["test_idx"]

if len(test_idx) != len(df):
    raise ValueError("Test index count does not match predictions.")

if X.shape[1] != 22:
    raise ValueError("Expected 22 EEG channels.")

# Match every prediction to its original dataset window.
df["dataset_index"] = test_idx
df["patient"] = patients[test_idx].astype(str)

rng = np.random.default_rng(RANDOM_SEED)

# Select three groups.
fp_mask = (
    (df["patient"] == "chb05") &
    (df["actual_label"] == 0) &
    (df["predicted_label"] == 1)
)

correct_mask = (
    (df["patient"] == "chb05") &
    (df["actual_label"] == 0) &
    (df["predicted_label"] == 0)
)

training_idx = np.concatenate([
    split["train_idx"],
])

training_nonseizure = training_idx[
    np.isin(patients[training_idx], [
        "chb01", "chb02", "chb04",
        "chb06", "chb07", "chb09", "chb10"
    ]) &
    (np.load(os.path.join(DATA_DIR, "y.npy"), mmap_mode="r")[training_idx] == 0)
]

groups = {
    "CHB05_false_positives": df.loc[
        fp_mask, "dataset_index"
    ].to_numpy(dtype=int),

    "CHB05_correct_nonseizure": df.loc[
        correct_mask, "dataset_index"
    ].to_numpy(dtype=int),

    "Training_nonseizure": training_nonseizure
}

print("\nGROUP SIZES")

for name, indices in groups.items():
    print(name, ":", len(indices))

print("\nSampling windows and analyzing 22 EEG channels...")

channel_names = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8",
    "P8-O2", "FZ-CZ", "CZ-PZ",
    "P7-T7", "T7-FT9", "FT9-FT10", "FT10-T8"
]

all_results = []

for group_name, indices in groups.items():

    if len(indices) == 0:
        print("Skipping empty group:", group_name)
        continue

    selected = rng.choice(
        indices,
        size=min(SAMPLE_SIZE, len(indices)),
        replace=False
    )

    for channel in range(22):

        amplitudes = []
        std_values = []
        percentile_values = []

        for index in selected:
            signal = np.asarray(X[index, channel, :], dtype=np.float64)

            amplitudes.append(np.median(np.abs(signal)))
            std_values.append(np.std(signal))
            percentile_values.append(
                np.percentile(np.abs(signal), 95)
            )

        all_results.append({
            "group": group_name,
            "channel_index": channel,
            "channel_name": channel_names[channel],
            "sampled_windows": len(selected),
            "median_amplitude": np.median(amplitudes),
            "median_std": np.median(std_values),
            "median_95th_percentile": np.median(percentile_values)
        })

result = pd.DataFrame(all_results)

os.makedirs(RESULT_DIR, exist_ok=True)

result.to_csv(
    os.path.join(RESULT_DIR, "false_positive_signal_comparison.csv"),
    index=False
)

print("\nCHANNEL-WISE SIGNAL COMPARISON")

for channel in range(22):

    part = result[result["channel_index"] == channel]

    print("\n", channel, channel_names[channel])

    print(part[[
        "group",
        "median_amplitude",
        "median_std",
        "median_95th_percentile"
    ]].to_string(index=False))

print("\nANALYSIS COMPLETED")
print("Saved: results/false_positive_signal_comparison.csv")
