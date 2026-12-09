import mne
import matplotlib.pyplot as plt

# Load original EEG
original = mne.io.read_raw_edf(
    "data/raw/chb01_01.edf",
    preload=True
)

# Load filtered EEG
filtered = mne.io.read_raw_fif(
    "data/processed/chb01_01_filtered_raw.fif",
    preload=True
)

# Select the first EEG channel
channel = original.ch_names[0]

# Get 10 seconds of signal
original_data = original.get_data(
    picks=[channel], start=0, stop=int(original.info["sfreq"] * 10)
)[0]

filtered_data = filtered.get_data(
    picks=[channel], start=0, stop=int(filtered.info["sfreq"] * 10)
)[0]

# Create time axis
time = original.times[:len(original_data)]

# Plot comparison
plt.figure(figsize=(12, 6))

plt.subplot(2, 1, 1)
plt.plot(time, original_data)
plt.title("Original EEG Signal")
plt.ylabel("Amplitude (V)")

plt.subplot(2, 1, 2)
plt.plot(time, filtered_data)
plt.title("Filtered EEG Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (V)")

plt.tight_layout()
plt.show(block=True)