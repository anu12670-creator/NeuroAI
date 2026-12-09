
import pandas as pd
from pathlib import Path

INPUT_FILE = Path("results/chb05_false_positive_channel_comparison.csv")
OUTPUT_FILE = Path("results/chb05_recording_channel_comparison.csv")

df = pd.read_csv(INPUT_FILE)

# Identify the strongest channel differences
df = df.sort_values("FP_to_TN_ratio", ascending=False)

print("\nCHB05 CHANNEL-LEVEL VARIABILITY")
print(df.to_string(index=False))

print("\nTOP 5 CHANNELS WITH HIGHER FALSE-POSITIVE VARIABILITY")
print(
    df[df["FP_to_TN_ratio"] > 1]
    .head(5)
    .to_string(index=False)
)

print("\nTOP 5 CHANNELS WITH LOWER FALSE-POSITIVE VARIABILITY")
print(
    df[df["FP_to_TN_ratio"] < 1]
    .sort_values("FP_to_TN_ratio")
    .head(5)
    .to_string(index=False)
)

print(
    "\nNote: This input file contains pooled CHB05 results, "
    "not separate recording-level results."
)
print("Analysis completed.")
