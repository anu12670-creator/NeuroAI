
import pandas as pd

FILE = "results/neuroai_v3_test_predictions.csv"

df = pd.read_csv(FILE)

# Reattach recording names using the saved test split
import numpy as np

patients = np.load("data/processed/expanded_dataset_v3/patients.npy")
recordings = np.load("data/processed/expanded_dataset_v3/recordings.npy")
splits = np.load("data/processed/expanded_dataset_v3/patient_split_indices.npz")

test_idx = splits["test_idx"]

df["recording"] = recordings[test_idx]

events = {
    "chb05_13.edf": (1086, 1196),
    "chb05_22.edf": (2348, 2465),
}

for recording, (start, end) in events.items():
    x = df[df["recording"] == recording].copy()

    x["window_number"] = x.groupby("recording").cumcount()
    x["window_start_seconds"] = x["window_number"] * 10
    x["window_end_seconds"] = x["window_start_seconds"] + 10

    # Show predictions from 120 seconds before through 120 seconds after
    # the annotated seizure interval.
    selected = x[
        (x["window_start_seconds"] >= start - 120) &
        (x["window_start_seconds"] <= end + 120)
    ]

    print("\n" + "=" * 75)
    print("RECORDING:", recording)
    print("ANNOTATED SEIZURE:", start, "-", end, "seconds")
    print("=" * 75)

    print(
        selected[
            [
                "window_start_seconds",
                "window_end_seconds",
                "actual_label",
                "predicted_probability",
                "predicted_label",
            ]
        ].to_string(index=False)
    )
