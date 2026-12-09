
import numpy as np
import pandas as pd

DATA = "data/processed/expanded_dataset_v3/X.npy"
PREDICTIONS = "results/neuroai_v3_test_predictions_threshold_047.csv"

WINDOW_SECONDS = 10
SAMPLING_RATE = 256

bands = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 40)
}

print("Loading CHB05 predictions...")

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

print("False-positive windows:", len(fp_indices))
print("True-negative windows:", len(tn_indices))

print("\nLoading EEG dataset...")
X = np.load(DATA, mmap_mode="r")


def calculate_band_power(indices, group_name):
    results = []

    for count, idx in enumerate(indices, start=1):

        signal = np.asarray(X[idx], dtype=np.float32)

        fft = np.fft.rfft(signal, axis=1)
        power = np.abs(fft) ** 2

        frequencies = np.fft.rfftfreq(
            signal.shape[1],
            d=1 / SAMPLING_RATE
        )

        row = {}

        for band, (low, high) in bands.items():

            mask = (
                (frequencies >= low) &
                (frequencies < high)
            )

            row[band] = float(
                np.mean(power[:, mask])
            )

        results.append(row)

        if count % 200 == 0:
            print(
                group_name,
                "processed:",
                count,
                "/",
                len(indices)
            )

    return pd.DataFrame(results)


print("\nCalculating false-positive frequency power...")
fp = calculate_band_power(fp_indices, "FP")

print("\nCalculating true-negative frequency power...")
tn = calculate_band_power(tn_indices, "TN")

summary = pd.DataFrame({
    "Frequency_Band": list(bands.keys()),

    "False_Positive_Mean": [
        fp[band].mean() for band in bands
    ],

    "True_Negative_Mean": [
        tn[band].mean() for band in bands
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
print("\nFREQUENCY ANALYSIS COMPLETED")
