import numpy as np
import pandas as pd

BASE = "data/processed/expanded_dataset_v3/"
THRESHOLD = 0.457948

# Load predictions and recording metadata
df = pd.read_csv("results/neuroai_v3_test_predictions.csv")

split = np.load(BASE + "patient_split_indices.npz")
recordings = np.load(BASE + "recordings.npy")

df["recording"] = recordings[split["test_idx"]]

# Select the complete CHB08_05 recording
x = df[df["recording"] == "chb08_05.edf"].copy()

# Restore original chronological window positions
x["window_number"] = np.arange(len(x))
x["start_seconds"] = x["window_number"] * 10

# Select false-positive windows
x = x[
    (x["actual_label"] == 0) &
    (x["predicted_probability"] >= THRESHOLD)
].copy()

# Group consecutive false-positive windows
x = x.sort_values("window_number")
x["group"] = (
    x["window_number"].diff().ne(1)
).cumsum()

result = x.groupby("group").agg(
    start_seconds=("start_seconds", "min"),
    last_window=("window_number", "max"),
    window_count=("window_number", "size"),
    max_probability=("predicted_probability", "max")
).reset_index(drop=True)

result["end_seconds"] = (result["last_window"] + 1) * 10

result = result[
    ["start_seconds", "end_seconds", "window_count", "max_probability"]
]

result.to_csv(
    "results/chb08_05_false_positive_intervals.csv",
    index=False
)

print("\nCHB08_05 FALSE-POSITIVE INTERVALS")
print(result.to_string(index=False))

print("\nTotal false-positive windows:", len(x))
print("Total false-positive episodes:", len(result))
print("\nSaved: results/chb08_05_false_positive_intervals.csv")