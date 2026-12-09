
import os
import numpy as np
import mne

# Project folders
RAW_DIR = "data/raw"
OUTPUT_DIR = "data/processed/new_dataset"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Verified seizure timings in seconds
recordings = {
    # CHB01
    "chb01_01.edf": [],
    "chb01_03.edf": [(2996, 3036)],
    "chb01_04.edf": [(1467, 1494)],

    # CHB02
    "chb02_01.edf": [],
    "chb02_16.edf": [(130, 212)],
    "chb02_16+.edf": [(2972, 3053)],
    "chb02_19.edf": [(3369, 3378)],

    # CHB03
    "chb03_01.edf": [(362, 414)],
    "chb03_02.edf": [(731, 796)],
    "chb03_03.edf": [(432, 501)],
    "chb03_04.edf": [(2162, 2214)],
    "chb03_34.edf": [(1982, 2029)],
    "chb03_35.edf": [(2592, 2656)],
    "chb03_36.edf": [(1725, 1778)]
}

# Window settings
WINDOW_SECONDS = 10

all_windows = []
all_labels = []
all_patients = []
all_recordings = []

# Process every recording
for filename, seizure_intervals in recordings.items():

    file_path = os.path.join(RAW_DIR, filename)

    if not os.path.exists(file_path):
        print(f"Missing file: {filename}")
        continue

    print(f"\nLoading: {filename}")

    try:
        raw = mne.io.read_raw_edf(
            file_path,
            preload=True,
            verbose=False
        )

        # Select EEG channels
        raw.pick("eeg")

        data = raw.get_data()
        sfreq = int(raw.info["sfreq"])

        window_size = WINDOW_SECONDS * sfreq
        total_samples = data.shape[1]

        # Create 10-second windows
        for start in range(
            0,
            total_samples - window_size + 1,
            window_size
        ):

            end = start + window_size

            start_time = start / sfreq
            end_time = end / sfreq

            label = 0

            # Label seizure windows
            for seizure_start, seizure_end in seizure_intervals:

                if (
                    start_time < seizure_end
                    and end_time > seizure_start
                ):
                    label = 1
                    break

            window = data[:, start:end]

            all_windows.append(window)
            all_labels.append(label)
            all_patients.append(filename[:5])
            all_recordings.append(filename)

        print(f"Finished: {filename}")

    except Exception as error:
        print(f"Error processing {filename}: {error}")

# Convert lists into NumPy arrays
if len(all_windows) == 0:
    raise RuntimeError("No EEG windows were created. Check your files.")

X = np.array(all_windows, dtype=np.float32)
y = np.array(all_labels, dtype=np.int64)

patients = np.array(all_patients)
recording_names = np.array(all_recordings)

# Save dataset
np.save(os.path.join(OUTPUT_DIR, "X.npy"), X)
np.save(os.path.join(OUTPUT_DIR, "y.npy"), y)
np.save(os.path.join(OUTPUT_DIR, "patients.npy"), patients)
np.save(os.path.join(OUTPUT_DIR, "recordings.npy"), recording_names)

# Display dataset results
print("\n================================")
print("DATASET CREATION COMPLETED")
print("================================")

print("Total windows:", len(X))
print("Seizure windows:", np.sum(y == 1))
print("Non-seizure windows:", np.sum(y == 0))
print("Dataset shape:", X.shape)

print("\nPatient distribution:")

for patient in np.unique(patients):

    mask = patients == patient

    print(
        patient,
        "| Total:", np.sum(mask),
        "| Seizure:", np.sum(y[mask] == 1),
        "| Non-seizure:", np.sum(y[mask] == 0)
    )

print("\nAll dataset files saved successfully!")
