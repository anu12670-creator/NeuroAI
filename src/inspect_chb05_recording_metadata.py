
import os
import glob
import mne
import pandas as pd

RAW_DIR = "data/raw"
OUTPUT_DIR = "results"

rows = []

files = sorted(
    glob.glob(os.path.join(RAW_DIR, "chb05_*.edf"))
)

print("CHB05 EDF RECORDING METADATA ANALYSIS")
print("Files found:", len(files))

for filepath in files:

    filename = os.path.basename(filepath)

    print("\nInspecting:", filename)

    try:
        raw = mne.io.read_raw_edf(
            filepath,
            preload=False,
            verbose=False
        )

        channel_names = raw.ch_names

        eeg_channels = [
            name for name, kind in zip(
                raw.ch_names,
                raw.get_channel_types()
            )
            if kind == "eeg"
        ]

        non_eeg_channels = [
            name for name, kind in zip(
                raw.ch_names,
                raw.get_channel_types()
            )
            if kind != "eeg"
        ]

        rows.append({
            "recording": filename,
            "sampling_rate": raw.info["sfreq"],
            "total_channels": len(raw.ch_names),
            "eeg_channels": len(eeg_channels),
            "non_eeg_channels": ", ".join(non_eeg_channels),
            "duration_seconds": raw.n_times / raw.info["sfreq"],
            "channel_names": ", ".join(channel_names)
        })

        print("Sampling rate:", raw.info["sfreq"])
        print("Total channels:", len(channel_names))
        print("EEG channels:", len(eeg_channels))
        print("Non-EEG channels:", non_eeg_channels)
        print("Duration:", round(
            raw.n_times / raw.info["sfreq"], 2
        ), "seconds")

        del raw

    except Exception as error:
        print("ERROR:", error)

        rows.append({
            "recording": filename,
            "error": str(error)
        })

df = pd.DataFrame(rows)

output_path = os.path.join(
    OUTPUT_DIR,
    "chb05_recording_metadata.csv"
)

df.to_csv(output_path, index=False)

print("\nMETADATA ANALYSIS COMPLETED")
print("Saved:", output_path)

if not df.empty:
    print("\nSUMMARY:")
    print(
        df.drop(
            columns=["channel_names"],
            errors="ignore"
        ).to_string(index=False)
    )
