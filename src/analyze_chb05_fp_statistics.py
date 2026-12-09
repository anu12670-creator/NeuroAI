
import numpy as np
import pandas as pd
from scipy.stats import (
    ttest_ind,
    mannwhitneyu,
    bootstrap
)

FILE = "results/chb05_fp_frequency_comparison.csv"

# Load the individual-window frequency data
DATA = "data/processed/expanded_dataset_v3/X.npy"
PREDICTIONS = "results/neuroai_v3_test_predictions_threshold_047.csv"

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

X = np.load(DATA, mmap_mode="r")

bands = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 40)
}

def calculate_power(indices):
    output = []

    for idx in indices:
        signal = np.asarray(X[idx], dtype=np.float32)

        fft = np.fft.rfft(signal, axis=1)
        power = np.abs(fft) ** 2
        freq = np.fft.rfftfreq(signal.shape[1], d=1/256)

        row = {}

        for band, (low, high) in bands.items():
            mask = (freq >= low) & (freq < high)
            row[band] = np.mean(power[:, mask])

        output.append(row)

    return pd.DataFrame(output)

print("Calculating individual-window frequency power...")

fp = calculate_power(fp_indices)
tn = calculate_power(tn_indices)

results = []

for band in bands:
    a = fp[band].to_numpy()
    b = tn[band].to_numpy()

    welch = ttest_ind(a, b, equal_var=False)
    mw = mannwhitneyu(a, b, alternative="two-sided")

    pooled_sd = np.sqrt(
        ((len(a)-1)*np.var(a, ddof=1) +
         (len(b)-1)*np.var(b, ddof=1)) /
        (len(a)+len(b)-2)
    )

    cohen_d = (np.mean(a) - np.mean(b)) / pooled_sd

    results.append({
        "Band": band,
        "FP_Mean": np.mean(a),
        "TN_Mean": np.mean(b),
        "Cohens_d": cohen_d,
        "Welch_t": welch.statistic,
        "Welch_p": welch.pvalue,
        "Mann_Whitney_U": mw.statistic,
        "Mann_Whitney_p": mw.pvalue
    })

result = pd.DataFrame(results)

# Benjamini-Hochberg correction for five band comparisons
p = result["Mann_Whitney_p"].to_numpy()
order = np.argsort(p)
adjusted = np.empty(len(p))
running_min = 1.0

for rank_index in range(len(p)-1, -1, -1):
    original_index = order[rank_index]
    rank = rank_index + 1
    value = p[original_index] * len(p) / rank
    running_min = min(running_min, value)
    adjusted[original_index] = min(running_min, 1.0)

result["Mann_Whitney_p_adjusted"] = adjusted

print("\nCHB05 FREQUENCY STATISTICAL RESULTS")
print(result.round(6).to_string(index=False))

output = "results/chb05_fp_frequency_statistics.csv"
result.to_csv(output, index=False)

print("\nSaved:", output)
print("\nSTATISTICAL ANALYSIS COMPLETED")
