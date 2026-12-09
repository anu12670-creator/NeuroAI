
import numpy as np
import pandas as pd

DATA = "data/processed/expanded_dataset_v3/X.npy"
PREDICTIONS = "results/neuroai_v3_test_predictions_threshold_047.csv"

X = np.load(DATA, mmap_mode="r")
df = pd.read_csv(PREDICTIONS)

df = df[
    (df["patient"].astype(str).str.lower() == "chb05") &
    (df["actual_label"] == 0)
].copy()

fp_indices = df.loc[
    df["predicted_label"] == 1, "dataset_index"
].astype(int).to_numpy()

tn_indices = df.loc[
    df["predicted_label"] == 0, "dataset_index"
].astype(int).to_numpy()

bands = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 40)
}

def calculate_band_power(indices):
    results = []

    for idx in indices:
        signal = np.asarray(X[idx], dtype=np.float32)

        # Average power across EEG channels
        fft = np.fft.rfft(signal, axis=1)
        power = np.abs(fft) ** 2
        frequencies = np.fft.rfftfreq(
            signal.shape[1], d=1 / 256
        )

        row = {}

        for band, (low, high) in bands.items():
            mask = (frequencies >= low) & (frequencies < high)
            row[band] = float(np.mean(power[:, mask]))

        results.append(row)

    return pd.DataFrame(results)

print("Calculating false-positive frequency power...")
fp = calculate_band_power(fp_indices)

print("Calculating true-negative frequency power...")
tn = calculate_band_power(tn_indices)

summary = pd.DataFrame({
    "Frequency_Band": list(bands.keys()),
    "False_Positive_Mean": [
        fp[b].mean() for b in bands
    ],
    "True_Negative_Mean": [
        tn[b].mean() for b in bands
    ]
})

summary["FP_TN_Ratio"] = (
    summary["False_Positive_Mean"] /
    summary["True_Negative_Mean"].replace(0, np.nan)
)

print("\nCHB05 FREQUENCY BAND COMPARISON")
print(summary.round(4).to_string(index=False))

output = "results/chb05_fp_frequency_comparison.csv"
summary.to_csv(output, index=False)

print("\nSaved:", output)
