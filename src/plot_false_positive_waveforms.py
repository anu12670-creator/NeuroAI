
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = "data/processed/expanded_dataset_v3"
RESULT_DIR = "results"

print("Loading EEG data...")

X = np.load(os.path.join(DATA_DIR, "X.npy"), mmap_mode="r")
patients = np.load(os.path.join(DATA_DIR, "patients.npy"))
split = np.load(os.path.join(DATA_DIR, "patient_split_indices.npz"))

df = pd.read_csv(
    os.path.join(RESULT_DIR, "neuroai_v3_test_predictions.csv")
)

test_idx = split["test_idx"]

if len(df) != len(test_idx):
    raise ValueError("Prediction and test index counts do not match.")

df["dataset_index"] = test_idx
df["patient"] = patients[test_idx].astype(str)

# Select representative windows.
false_positive = df[
    (df["patient"] == "chb05") &
    (df["actual_label"] == 0) &
    (df["predicted_label"] == 1)
]

correct_nonseizure = df[
    (df["patient"] == "chb05") &
    (df["actual_label"] == 0) &
    (df["predicted_label"] == 0)
]

training_indices = split["train_idx"]
y = np.load(os.path.join(DATA_DIR, "y.npy"), mmap_mode="r")

training_nonseizure = training_indices[
    (y[training_indices] == 0) &
    np.isin(
        patients[training_indices],
        ["chb01", "chb02", "chb04", "chb06", "chb07", "chb09", "chb10"]
    )
]

if len(false_positive) == 0:
    raise ValueError("No CHB05 false-positive window found.")

if len(correct_nonseizure) == 0:
    raise ValueError("No correctly classified CHB05 non-seizure window found.")

if len(training_nonseizure) == 0:
    raise ValueError("No training non-seizure window found.")

# Select a high-confidence false positive and representative comparison windows.
fp_row = false_positive.sort_values(
    "predicted_probability", ascending=False
).iloc[0]

correct_row = correct_nonseizure.iloc[0]

rng = np.random.default_rng(42)
train_index = int(rng.choice(training_nonseizure))

examples = [
    (
        "CHB05 False Positive",
        int(fp_row["dataset_index"]),
        float(fp_row["predicted_probability"])
    ),
    (
        "CHB05 Correct Non-Seizure",
        int(correct_row["dataset_index"]),
        float(correct_row["predicted_probability"])
    ),
    (
        "Training Non-Seizure",
        train_index,
        None
    )
]

print("\nSelected examples:")
for name, index, probability in examples:
    print(name, "| Dataset index:", index, "| Probability:", probability)

channel_names = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ", "P7-T7", "T7-FT9",
    "FT9-FT10", "FT10-T8"
]

# Plot all 22 channels, vertically offset for visibility.
fig, axes = plt.subplots(
    3, 1,
    figsize=(16, 14),
    sharex=True
)

sampling_rate = 256
time = np.arange(2560) / sampling_rate

for ax, (name, index, probability) in zip(axes, examples):

    signal = np.asarray(X[index], dtype=np.float64)

    # Use a common scale within each example for visual comparison.
    channel_scale = np.percentile(np.abs(signal), 95)
    if not np.isfinite(channel_scale) or channel_scale <= 0:
        channel_scale = 1.0

    normalized = signal / channel_scale

    for channel in range(22):
        offset = (21 - channel) * 3
        ax.plot(
            time,
            normalized[channel] + offset,
            linewidth=0.45
        )

    ax.set_yticks([
        (21 - i) * 3 for i in range(22)
    ])
    ax.set_yticklabels(channel_names, fontsize=7)
    ax.set_title(
        name + (
            f" | Model probability: {probability:.4f}"
            if probability is not None else ""
        )
    )
    ax.set_ylabel("EEG channels")
    ax.grid(True, alpha=0.2)

axes[-1].set_xlabel("Time (seconds)")
fig.suptitle(
    "NeuroAI V3 - EEG Waveform Comparison (10-second windows)",
    fontsize=14
)

plt.tight_layout()

os.makedirs(RESULT_DIR, exist_ok=True)

output_path = os.path.join(
    RESULT_DIR,
    "false_positive_waveform_comparison.png"
)

plt.savefig(output_path, dpi=160)
plt.close()

print("\nWAVEFORM COMPARISON COMPLETED")
print("Saved:", output_path)
print("Note: Each example is independently scaled for visualization.")
