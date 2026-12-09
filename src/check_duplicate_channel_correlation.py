
import os
import glob
import numpy as np
import pandas as pd
import mne

RAW_DIR = "data/raw"
OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

edf_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.edf")))
results = []

print("CHECKING BOTH T8-P8 CHANNELS")
print("Recordings found:", len(edf_files))

for filepath in edf_files:

    filename = os.path.basename(filepath)
    print("\nChecking:", filename)

    try:
        raw = mne.io.read_raw_edf(
            filepath,
            preload=True,
            verbose=False
        )

        matching = [
            i for i, name in enumerate(raw.ch_names)
            if name.startswith("T8-P8")
        ]

        if len(matching) != 2:
            print("Expected two T8-P8 channels; found:", len(matching))
            continue

        signals = raw.get_data(picks=matching)

        a = signals[0]
        b = signals[1]

        correlation = float(np.corrcoef(a, b)[0, 1])
        std_a = float(np.std(a))
        std_b = float(np.std(b))
        difference = float(np.median(np.abs(a - b)))

        results.append({
            "recording": filename,
            "channel_1": raw.ch_names[matching[0]],
            "channel_2": raw.ch_names[matching[1]],
            "correlation": correlation,
            "channel_1_std": std_a,
            "channel_2_std": std_b,
            "median_absolute_difference": difference
        })

        print("Correlation:", round(correlation, 6))
        print("Channel 1 STD:", round(std_a, 8))
        print("Channel 2 STD:", round(std_b, 8))
        print("Median difference:", round(difference, 8))

        raw.close()

    except Exception as error:
        print("ERROR:", error)

df = pd.DataFrame(results)

output_file = os.path.join(
    OUTPUT_DIR,
    "duplicate_channel_correlation.csv"
)

df.to_csv(output_file, index=False)

print("\n" + "=" * 60)
print("DUPLICATE CHANNEL INVESTIGATION SUMMARY")
print("=" * 60)

print("Successfully checked:", len(df))

if len(df) > 0:
    print("Median correlation:", round(df["correlation"].median(), 6))
    print("Minimum correlation:", round(df["correlation"].min(), 6))
    print("Maximum correlation:", round(df["correlation"].max(), 6))

print("\nReport saved:", output_file)
print("DUPLICATE CHANNEL INVESTIGATION COMPLETED")
