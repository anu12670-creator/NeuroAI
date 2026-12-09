
import os
import glob
import mne
import pandas as pd

RAW_DIR = "data/raw"
OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

edf_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.edf")))

print("NEUROAI CHANNEL ORDER INVESTIGATION")
print("EDF recordings found:", len(edf_files))

reference_channels = None
results = []

for filepath in edf_files:

    filename = os.path.basename(filepath)
    print("\nChecking:", filename)

    try:
        raw = mne.io.read_raw_edf(
            filepath,
            preload=False,
            verbose=False
        )

        eeg_channels = [
            name for name, channel_type
            in zip(raw.ch_names, raw.get_channel_types())
            if channel_type == "eeg"
        ]

        duplicates = [
            name for name in set(eeg_channels)
            if eeg_channels.count(name) > 1
        ]

        if reference_channels is None:
            reference_channels = eeg_channels.copy()

        missing = [
            name for name in reference_channels
            if name not in eeg_channels
        ]

        extra = [
            name for name in eeg_channels
            if name not in reference_channels
        ]

        same_order = eeg_channels == reference_channels

        results.append({
            "recording": filename,
            "eeg_channel_count": len(eeg_channels),
            "same_order_as_reference": same_order,
            "missing_channels": ", ".join(missing),
            "extra_channels": ", ".join(extra),
            "duplicate_channels": ", ".join(duplicates),
            "channel_order": " | ".join(eeg_channels)
        })

        print("EEG channels:", len(eeg_channels))
        print("Same order:", same_order)
        print("Missing:", missing)
        print("Extra:", extra)
        print("Duplicates:", duplicates)

        raw.close()

    except Exception as error:
        print("ERROR:", error)

        results.append({
            "recording": filename,
            "eeg_channel_count": 0,
            "same_order_as_reference": False,
            "missing_channels": "",
            "extra_channels": "",
            "duplicate_channels": "",
            "channel_order": "",
        })

df = pd.DataFrame(results)

output_file = os.path.join(
    OUTPUT_DIR,
    "all_recordings_channel_order.csv"
)

df.to_csv(output_file, index=False)

print("\n" + "=" * 65)
print("CHANNEL ORDER INVESTIGATION SUMMARY")
print("=" * 65)

print("Total recordings checked:", len(df))

if len(df) > 0:
    print("Same channel order:", int(df["same_order_as_reference"].sum()))
    print("Different channel order:", int((~df["same_order_as_reference"]).sum()))
    print("Recordings with duplicate channels:",
          int((df["duplicate_channels"] != "").sum()))
    print("Recordings with missing channels:",
          int((df["missing_channels"] != "").sum()))

print("\nDetailed report:", output_file)
print("CHANNEL ORDER INVESTIGATION COMPLETED")
