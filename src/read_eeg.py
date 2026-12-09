import mne
import os

# Path to our EEG recording
file_path = "data/raw/chb01_01.edf"

# Check whether the file exists
if os.path.exists(file_path):

    # Read the EEG recording
    raw = mne.io.read_raw_edf(file_path, preload=False)

    # Display recording information
    print("\nNEUROAI - EEG RECORDING INFORMATION")
    print("-----------------------------------")

    print("Number of EEG channels:", len(raw.ch_names))
    print("Channel names:", raw.ch_names)
    print("Sampling frequency:", raw.info["sfreq"], "Hz")
    print("Recording duration:", raw.times[-1], "seconds")

else:
    print("EEG file not found. Check the file location.")