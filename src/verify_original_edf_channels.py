
import os
import glob
import pandas as pd
from collections import Counter

RAW_DIR = "data/raw"
OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

edf_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.edf")))

print("ORIGINAL EDF HEADER VALIDATION")
print("Recordings found:", len(edf_files))

results = []
reference_channels = None


def read_original_labels(filepath):

    with open(filepath, "rb") as file:
        header = file.read(256)

        if len(header) < 256:
            raise ValueError("Incomplete EDF header")

        number_of_signals = int(
            header[252:256].decode("ascii").strip()
        )

        if number_of_signals <= 0:
            raise ValueError("Invalid signal count")

        remaining_header = file.read(number_of_signals * 256)

        if len(remaining_header) < number_of_signals * 256:
            raise ValueError("Incomplete signal header")

        labels_block = remaining_header[:number_of_signals * 16]

        labels = []

        for i in range(number_of_signals):
            start = i * 16
            end = start + 16

            label = labels_block[start:end].decode(
                "latin-1"
            ).strip()

            labels.append(label)

    return labels


for filepath in edf_files:

    filename = os.path.basename(filepath)

    print("\nChecking:", filename)

    try:
        labels = read_original_labels(filepath)

        normalized = [
            label.strip().upper()
            for label in labels
        ]

        counts = Counter(normalized)

        duplicates = [
            name for name, count in counts.items()
            if count > 1
        ]

        non_eeg = [
            name for name in normalized
            if "ECG" in name or "VNS" in name
        ]

        eeg_candidates = [
            name for name in normalized
            if "ECG" not in name and "VNS" not in name
        ]

        if reference_channels is None and len(eeg_candidates) == 23:
            reference_channels = eeg_candidates.copy()

        same_order = (
            eeg_candidates == reference_channels
            if reference_channels is not None
            else False
        )

        results.append({
            "recording": filename,
            "total_signals": len(labels),
            "candidate_eeg_channels": len(eeg_candidates),
            "duplicate_original_labels": " | ".join(duplicates),
            "suspected_non_eeg_channels": " | ".join(non_eeg),
            "same_candidate_order": same_order,
            "original_labels": " | ".join(labels)
        })

        print("Total signals:", len(labels))
        print("EEG candidates:", len(eeg_candidates))
        print("Original duplicates:", duplicates)
        print("Suspected non-EEG:", non_eeg)
        print("Same candidate order:", same_order)

    except Exception as error:

        print("ERROR:", error)

        results.append({
            "recording": filename,
            "total_signals": 0,
            "candidate_eeg_channels": 0,
            "duplicate_original_labels": "",
            "suspected_non_eeg_channels": "",
            "same_candidate_order": False,
            "original_labels": "",
        })


df = pd.DataFrame(results)

output_file = os.path.join(
    OUTPUT_DIR,
    "original_edf_channel_validation.csv"
)

df.to_csv(output_file, index=False)

print("\n" + "=" * 65)
print("ORIGINAL EDF VALIDATION SUMMARY")
print("=" * 65)

print("Total recordings:", len(df))
print(
    "Recordings with original duplicate labels:",
    int((df["duplicate_original_labels"] != "").sum())
)
print(
    "Recordings with suspected ECG/VNS channels:",
    int((df["suspected_non_eeg_channels"] != "").sum())
)
print(
    "Recordings with 23 EEG candidates:",
    int((df["candidate_eeg_channels"] == 23).sum())
)
print(
    "Recordings with different candidate order:",
    int((~df["same_candidate_order"]).sum())
)

print("\nDetailed report:", output_file)
print("ORIGINAL EDF VALIDATION COMPLETED")
