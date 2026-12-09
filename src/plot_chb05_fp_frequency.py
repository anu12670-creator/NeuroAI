
import pandas as pd
import matplotlib.pyplot as plt

FILE = "results/chb05_fp_frequency_comparison.csv"

df = pd.read_csv(FILE)

plt.figure(figsize=(10, 6))

plt.bar(
    df["Frequency_Band"],
    df["FP_TN_Ratio"]
)

plt.axhline(
    y=1.0,
    linestyle="--",
    label="Equal power (ratio = 1)"
)

plt.title("CHB05 False Positive vs True Negative Frequency Power")
plt.xlabel("EEG Frequency Band")
plt.ylabel("False Positive / True Negative Power Ratio")

plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

output = "results/chb05_fp_frequency_comparison.png"

plt.savefig(output, dpi=300)
plt.show()

print("Chart saved:", output)
