import numpy as np
import pandas as pd

BASE = "data/processed/expanded_dataset_v3/"

df = pd.read_csv("results/neuroai_v3_test_predictions.csv")

split = np.load(BASE + "patient_split_indices.npz")
recordings = np.load(BASE + "recordings.npy")

df["recording"] = recordings[split["test_idx"]]

x = df[df["recording"] == "chb08_05.edf"].copy()

print("\nCHB08_05 RECORDING VALIDATION")
print("Total windows:", len(x))
print("\nActual label counts:")
print(x["actual_label"].value_counts().sort_index().to_string())

print("\nPrediction label counts:")
print(x["predicted_label"].value_counts().sort_index().to_string())

print("\nProbability summary:")
print(x["predicted_probability"].describe().to_string())

print("\nFirst 5 windows:")
print(x.head().to_string(index=False))

print("\nLast 5 windows:")
print(x.tail().to_string(index=False))