
import numpy as np
import pandas as pd

DATA = "data/processed/expanded_dataset_v3/X.npy"
PREDICTIONS = "results/neuroai_v3_test_predictions_threshold_047.csv"

FS = 256

bands = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 40)
}

print("Loading predictions...")

df = pd.read_csv(PREDICTIONS)

df = df[
    (df["patient"].astype(str).str.lower() == "chb05") &
    (df["actual_label"] == 0)
].copy()

X = np.load(DATA, mmap_mode="r")

def calculate_power(indices):
    results = []

    for idx in indices:
        signal = np.asarray(X[int(idx)], dtype=np.float32)

        fft = np.fft.rfft(signal, axis=1)
        power = np.abs(fft) ** 2
        frequencies = np.fft.rfftfreq(
            signal.shape[1], d=1 / FS
        )

        row = {}

        for band, (low, high) in bands.items():
            mask = (
                (frequencies >= low) &
                (frequencies < high)
            )
            row[band] = float(np.mean(power[:, mask]))

        results.append(row)

    return pd.DataFrame(results)


all_results = []

for recording, group in df.groupby("recording"):

    fp_indices = group.loc[
        group["predicted_label"] == 1,
        "dataset_index"
    ].astype(int).to_numpy()

    tn_indices = group.loc[
        group["predicted_label"] == 0,
        "dataset_index"
    ].astype(int).to_numpy()

    print("\nRecording:", recording)
    print("False positives:", len(fp_indices))
    print("True negatives:", len(tn_indices))

    if len(fp_indices) == 0 or len(tn_indices) == 0:
        print("Skipping: one group is empty.")
        continue

    fp = calculate_power(fp_indices)
    tn = calculate_power(tn_indices)

    for band in bands:
        fp_mean = fp[band].mean()
        tn_mean = tn[band].mean()

        ratio = (
            fp_mean / tn_mean
            if tn_mean != 0 else np.nan
        )

        all_results.append({
            "Recording": recording,
            "Frequency_Band": band,
            "FP_Windows": len(fp_indices),
            "TN_Windows": len(tn_indices),
            "FP_Mean_Power": fp_mean,
            "TN_Mean_Power": tn_mean,
            "FP_TN_Ratio": ratio
        })

result = pd.DataFrame(all_results)

print("\nRECORDING-LEVEL FREQUENCY COMPARISON")
print(result.round(6).to_string(index=False))

output = "results/chb05_recording_frequency_comparison.csv"
result.to_csv(output, index=False)

print("\nSaved:", output)
print("\nRECORDING-LEVEL ANALYSIS COMPLETED")
