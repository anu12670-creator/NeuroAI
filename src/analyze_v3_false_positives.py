
import pandas as pd
import numpy as np
import os

print("Loading V3 test predictions...")

df = pd.read_csv("results/neuroai_v3_test_predictions.csv")

df["false_positive"] = (
    (df["actual_label"] == 0) &
    (df["predicted_label"] == 1)
)

df["true_positive"] = (
    (df["actual_label"] == 1) &
    (df["predicted_label"] == 1)
)

df["false_negative"] = (
    (df["actual_label"] == 1) &
    (df["predicted_label"] == 0)
)

os.makedirs("results", exist_ok=True)

print("\n1. PATIENT-WISE ANALYSIS")

patient_report = df.groupby("patient").agg(
    total_windows=("actual_label", "size"),
    actual_seizures=("actual_label", "sum"),
    predicted_seizures=("predicted_label", "sum"),
    false_positives=("false_positive", "sum"),
    true_positives=("true_positive", "sum"),
    false_negatives=("false_negative", "sum"),
    average_probability=("predicted_probability", "mean")
).reset_index()

print(patient_report.to_string(index=False))

patient_report.to_csv(
    "results/v3_false_positives_by_patient.csv",
    index=False
)

print("\n2. FALSE POSITIVE PROBABILITY ANALYSIS")

fp = df[df["false_positive"]].copy()

print("Total false positives:", len(fp))

if len(fp) > 0:
    print("Mean probability:", round(fp["predicted_probability"].mean(), 4))
    print("Median probability:", round(fp["predicted_probability"].median(), 4))

    bins = [0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    labels = [
        "Below 0.5", "0.5 to 0.6", "0.6 to 0.7",
        "0.7 to 0.8", "0.8 to 0.9", "0.9 to 1.0"
    ]

    fp["probability_range"] = pd.cut(
        fp["predicted_probability"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    print(fp["probability_range"].value_counts().sort_index())

print("\n3. RECORDING-WISE ANALYSIS")

recording_path = "data/processed/expanded_dataset_v3/recordings.npy"

recording_map = np.load(recording_path, allow_pickle=True)

split = np.load(
    "data/processed/expanded_dataset_v3/patient_split_indices.npz"
)

test_indices = split["test_idx"]

print("Recording metadata count:", len(recording_map))
print("Test prediction count:", len(df))

if len(recording_map) != 33277:
    raise ValueError("Unexpected recording metadata length.")

if len(test_indices) != len(df):
    raise ValueError("Test index count does not match predictions.")

df["recording"] = recording_map[test_indices].astype(str)

recording_report = df.groupby(
    ["patient", "recording"]
).agg(
    windows=("actual_label", "size"),
    actual_seizures=("actual_label", "sum"),
    predicted_seizures=("predicted_label", "sum"),
    false_positives=("false_positive", "sum"),
    true_positives=("true_positive", "sum"),
    false_negatives=("false_negative", "sum"),
    mean_probability=("predicted_probability", "mean")
).reset_index()

recording_report = recording_report.sort_values(
    "false_positives",
    ascending=False
)

print("\nTOP 15 RECORDINGS WITH MOST FALSE POSITIVES")
print(recording_report.head(15).to_string(index=False))

recording_report.to_csv(
    "results/v3_false_positives_by_recording.csv",
    index=False
)

print("\nANALYSIS COMPLETED")
print("Saved patient and recording reports.")
