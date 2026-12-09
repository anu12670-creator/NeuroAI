
import mne
import numpy as np
import os

# Create output folder
os.makedirs("data/processed", exist_ok=True)

# Load new EEG recording
file_path = "data/raw/chb01_04.edf"

raw = mne.io.read_raw_edf(file_path, preload=True)

# Select EEG channels
raw.pick("eeg")

sfreq = raw.info["sfreq"]

# --------------------------------
# 1. Extract seizure EEG data
# --------------------------------

seizure_start = 1467
seizure_end = 1494

seizure_data = raw.get_data(
    start=int(seizure_start * sfreq),
    stop=int(seizure_end * sfreq)
)

# --------------------------------
# 2. Extract non-seizure EEG data
# --------------------------------

normal_start = 1000
normal_end = 1040

normal_data = raw.get_data(
    start=int(normal_start * sfreq),
    stop=int(normal_end * sfreq)
)

# Save extracted data
np.save("data/processed/seizure_data.npy", seizure_data)
np.save("data/processed/non_seizure_data.npy", normal_data)

print("\nDATA EXTRACTION COMPLETED")
print("Seizure data shape:", seizure_data.shape)
print("Non-seizure data shape:", normal_data.shape)

print("\nBoth EEG datasets saved successfully!")
