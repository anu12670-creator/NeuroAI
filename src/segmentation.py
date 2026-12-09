import mne
import numpy as np
import os

# Load filtered EEG
file_path = "data/processed/chb01_01_filtered_raw.fif"

raw = mne.io.read_raw_fif(file_path, preload=True)

# Segment duration in seconds
segment_duration = 10

# Get sampling frequency
sfreq = raw.info["sfreq"]

# Calculate samples per segment
samples_per_segment = int(segment_duration * sfreq)

# Get EEG data
eeg_data = raw.get_data()

# Divide EEG into segments
segments = []

for start in range(0, eeg_data.shape[1], samples_per_segment):

    end = start + samples_per_segment

    if end <= eeg_data.shape[1]:
        segment = eeg_data[:, start:end]
        segments.append(segment)

segments = np.array(segments)

# Create output folder
os.makedirs("data/processed", exist_ok=True)

# Save segments
np.save("data/processed/eeg_segments.npy", segments)

print("EEG segmentation completed!")
print("Segment duration:", segment_duration, "seconds")
print("Total segments:", len(segments))
print("Segment shape:", segments.shape)