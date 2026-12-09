import mne
import matplotlib.pyplot as plt

file_path = "data/raw/chb01_01.edf"

raw = mne.io.read_raw_edf(file_path, preload=True)

raw.pick("eeg")

fig = raw.plot(
    duration=10,
    n_channels=10,
    scalings="auto",
    title="NeuroAI - EEG Signal Visualization",
    show=True
)

plt.show(block=True)