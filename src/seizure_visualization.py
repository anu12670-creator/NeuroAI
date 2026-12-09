
import mne
import matplotlib.pyplot as plt

# Load EEG file
file_path = "data/raw/chb01_03.edf"

raw = mne.io.read_raw_edf(file_path, preload=True)

# Seizure timing
seizure_start = 2996
seizure_end = 3036

# Extract seizure EEG data
sfreq = raw.info["sfreq"]

seizure_data = raw.get_data(
    start=int(seizure_start * sfreq),
    stop=int(seizure_end * sfreq)
)

# Create time axis
time = [i / sfreq for i in range(seizure_data.shape[1])]

# Select first EEG channel
plt.figure(figsize=(14, 5))

plt.plot(time, seizure_data[0] * 1_000_000)

plt.title("EEG Signal During Seizure")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (µV)")
plt.grid(True)

plt.tight_layout()
plt.savefig("data/processed/seizure_waveform.png")

plt.show()
