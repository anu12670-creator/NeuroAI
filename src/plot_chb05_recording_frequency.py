
import pandas as pd
import matplotlib.pyplot as plt

FILE = "results/chb05_recording_frequency_comparison.csv"

df = pd.read_csv(FILE)

pivot = df.pivot(
    index="Recording",
    columns="Frequency_Band",
    values="FP_TN_Ratio"
)

band_order = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]
pivot = pivot[band_order]

ax = pivot.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8
)

ax.axhline(
    y=1.0,
    linestyle="--",
    label="Equal power (ratio = 1)"
)

plt.title("CHB05 Recording-Level Frequency Comparison")
plt.xlabel("EEG Recording")
plt.ylabel("False Positive / True Negative Power Ratio")

plt.xticks(rotation=30, ha="right")
plt.legend(title="Frequency Band")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

output = "results/chb05_recording_frequency_comparison.png"

plt.savefig(output, dpi=300)
plt.show()

print("\nChart saved:", output)
