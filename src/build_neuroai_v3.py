
import os
import shutil
import numpy as np

SOURCE = "data/processed/expanded_dataset_v2"
DEST = "data/processed/expanded_dataset_v3"

os.makedirs(DEST, exist_ok=True)

print("Loading V2 dataset...")
X = np.load(os.path.join(SOURCE, "X.npy"), mmap_mode="r")

print("Original shape:", X.shape)

if X.shape != (33277, 23, 2560):
    raise ValueError(f"Unexpected dataset shape: {X.shape}")

if not np.array_equal(X[:, 14, :], X[:, 22, :]):
    raise ValueError("Duplicate channels are not identical. Stopping.")

print("Verified duplicate channels.")

output_path = os.path.join(DEST, "X.npy")
Y = np.lib.format.open_memmap(
    output_path,
    mode="w+",
    dtype=np.float32,
    shape=(X.shape[0], 22, X.shape[2])
)

for start in range(0, len(X), 64):
    end = min(start + 64, len(X))
    Y[start:end] = np.delete(X[start:end], 22, axis=1)
    print(f"Processed {end}/{len(X)} windows")

Y.flush()
del Y

for filename in [
    "y.npy",
    "patients.npy",
    "recordings.npy",
    "patient_split_indices.npz"
]:
    shutil.copy2(
        os.path.join(SOURCE, filename),
        os.path.join(DEST, filename)
    )

print("\nNEUROAI V3 DATASET CREATED")
print("New shape:", np.load(output_path, mmap_mode="r").shape)
print("Labels and patient splits copied.")
print("Original V2 dataset untouched.")
