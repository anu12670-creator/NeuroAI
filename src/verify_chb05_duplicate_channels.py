
import os
import glob
import numpy as np
import mne
import pandas as pd

RAW_DIR = "data/raw"
OUTPUT_DIR = "results"

rows = []

files = sorted(
    glob.glob(os.path.join(RAW_DIR, "chb05_*.edf"))
)

print("VERIFYING ORIGINAL CHB05 DUPLICATE CHANNEL SIGNALS")

for filepath in files:

    filename = os.path.basename(filepath)
    print("\nChecking:", filename)

    raw = mne.io.read_raw_edf(
        filepath,
        preload=True,
        verbose=False
    )

    names = raw.ch_names

    positions = [
        i for i, name in enumerate(names)
        if name.startswith("T8-P8")
    ]

    if len(positions) < 2:
        print("No duplicate T8-P8 pair found.")
        del raw
        continue

    first = raw.get_data(picks=[positions[0]])[0]
    second = raw.get_data(picks=[positions[1]])[0]

    correlation = np.corrcoef(first, second)[0, 1]
    identical = np.array_equal(first, second)
    max_difference = np.max(np.abs(first - second))

    rows.append({
        "recording": filename,
        "first_channel": names[positions[0]],
        "second_channel": names[positions[1]],
        "correlation": correlation,
        "identical": identical,
        "max_difference": max_difference
    })

    print("Channels:", names[positions[0]], "and", names[positions[1]])
    print("Correlation:", correlation)
    print("Identical signals:", identical)
    print("Maximum difference:", max_difference)

    del raw

df = pd.DataFrame(rows)

output_path = os.path.join(
    OUTPUT_DIR,
    "chb05_duplicate_channel_check.csv"
)

df.to_csv(output_path, index=False)

print("\nVERIFICATION COMPLETED")
print("Saved:", output_path)

if not df.empty:
    print("\nFINAL RESULTS:")
    print(df.to_string(index=False))
