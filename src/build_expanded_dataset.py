
import os
import re
import numpy as np
import mne

RAW_DIR = "data/raw"
OUTPUT_DIR = "data/processed/expanded_dataset"

os.makedirs(OUTPUT_DIR, exist_ok=True)

WINDOW_SECONDS = 10
TARGET_SFREQ = 256
WINDOW_SAMPLES = WINDOW_SECONDS * TARGET_SFREQ

# Existing CHB01-CHB03 recordings and seizure timings
recordings = {
    "chb01_01.edf": [],
    "chb01_03.edf": [(2996, 3036)],
    "chb01_04.edf": [(1467, 1494)],

    "chb02_01.edf": [],
    "chb02_16.edf": [(130, 212)],
    "chb02_16+.edf": [(2972, 3053)],
    "chb02_19.edf": [(3369, 3378)],

    "chb03_01.edf": [(362, 414)],
    "chb03_02.edf": [(731, 796)],
    "chb03_03.edf": [(432, 501)],
    "chb03_04.edf": [(2162, 2214)],
    "chb03_34.edf": [(1982, 2029)],
    "chb03_35.edf": [(2592, 2656)],
    "chb03_36.edf": [(1725, 1778)]
}

# Read newly verified CHB04-CHB10 seizure timings
timing_file = os.path.join(
    RAW_DIR, "verified_seizure_timings.txt"
)

current_filename = None
new_recordings = {}

with open(timing_file, "r", encoding="utf-8") as file:

    for line in file:

        filename_match = re.search(
            r"(chb\d{2}_[\w.+-]+\.edf)", line
        )

        if filename_match:
            current_filename = filename_match.group(1)
            new_recordings.setdefault(current_filename, [])

        timing_match = re.search(
            r"Seizure:\s*(\d+)\s*-\s*(\d+)\s*seconds",
            line,
            re.IGNORECASE
        )

        if timing_match and current_filename:
            start = int(timing_match.group(1))
            end = int(timing_match.group(2))

            if start >= end:
                raise ValueError(
                    f"Invalid timing in {current_filename}"
                )

            new_recordings[current_filename].append(
                (start, end)
            )

if len(new_recordings) != 33:
    raise RuntimeError(
        f"Expected 33 new recordings, "
        f"but found {len(new_recordings)}. "
        "Check the timing file."
    )

recordings.update(new_recordings)

print("Existing recordings:", 14)
print("New verified recordings:", len(new_recordings))
print("Total recordings:", len(recordings))

# First pass: check files and calculate dataset size
valid_recordings = []
reference_channels = None
total_windows = 0

for filename, intervals in recordings.items():

    file_path = os.path.join(RAW_DIR, filename)

    if not os.path.isfile(file_path):
        print("MISSING:", filename)
        continue

    try:
        raw = mne.io.read_raw_edf(
            file_path,
            preload=False,
            verbose=False
        )

        raw.pick("eeg")

        if raw.info["sfreq"] != TARGET_SFREQ:
            print("UNEXPECTED SAMPLING RATE:", filename)
            continue

        channels = raw.ch_names

        if reference_channels is None:
            reference_channels = channels.copy()

        if set(channels) != set(reference_channels):
            print("CHANNEL MISMATCH:", filename)
            continue

        raw.close()

        number_of_windows = (
            raw.n_times // WINDOW_SAMPLES
        )

        if number_of_windows == 0:
            print("TOO SHORT:", filename)
            continue

        valid_recordings.append(
            (filename, intervals, number_of_windows)
        )

        total_windows += number_of_windows

        print(
            "READY:", filename,
            "| Windows:", number_of_windows
        )

    except Exception as error:
        print("ERROR:", filename, error)

if not valid_recordings:
    raise RuntimeError("No valid recordings found.")

print("\nTotal windows to create:", total_windows)
print("EEG channels:", len(reference_channels))

# Create memory-mapped arrays to avoid loading the
# entire expanded dataset into RAM.
X_path = os.path.join(OUTPUT_DIR, "X.npy")
y_path = os.path.join(OUTPUT_DIR, "y.npy")

X = np.lib.format.open_memmap(
    X_path,
    mode="w+",
    dtype=np.float32,
    shape=(
        total_windows,
        len(reference_channels),
        WINDOW_SAMPLES
    )
)

y = np.lib.format.open_memmap(
    y_path,
    mode="w+",
    dtype=np.int64,
    shape=(total_windows,)
)

patients = np.empty(total_windows, dtype="U5")
recording_names = np.empty(total_windows, dtype="U30")

# Second pass: create EEG windows and labels
position = 0

for filename, intervals, expected_windows in valid_recordings:

    file_path = os.path.join(RAW_DIR, filename)

    print("\nPROCESSING:", filename)

    raw = mne.io.read_raw_edf(
        file_path,
        preload=True,
        verbose=False
    )

    raw.pick("eeg")
    raw.reorder_channels(reference_channels)

    data = raw.get_data()

    actual_windows = data.shape[1] // WINDOW_SAMPLES

    if actual_windows != expected_windows:
        raise RuntimeError(
            f"Window count changed for {filename}"
        )

    for index in range(actual_windows):

        start = index * WINDOW_SAMPLES
        end = start + WINDOW_SAMPLES

        start_time = start / TARGET_SFREQ
        end_time = end / TARGET_SFREQ

        label = 0

        for seizure_start, seizure_end in intervals:

            if (
                start_time < seizure_end
                and end_time > seizure_start
            ):
                label = 1
                break

        X[position] = data[:, start:end]
        y[position] = label

        patients[position] = filename[:5]
        recording_names[position] = filename

        position += 1

    raw.close()

    print("COMPLETED:", filename)

# Flush saved data to disk
X.flush()
y.flush()

np.save(
    os.path.join(OUTPUT_DIR, "patients.npy"),
    patients
)

np.save(
    os.path.join(OUTPUT_DIR, "recordings.npy"),
    recording_names
)

np.save(
    os.path.join(OUTPUT_DIR, "channels.npy"),
    np.array(reference_channels)
)

# Final results
print("\n====================================")
print("EXPANDED DATASET CREATION COMPLETED")
print("====================================")

print("Processed recordings:", len(valid_recordings))
print("Total windows:", position)
print("Seizure windows:", int(np.sum(y == 1)))
print("Non-seizure windows:", int(np.sum(y == 0)))
print("Dataset shape:", X.shape)

print("\nPatient distribution:")

for patient in np.unique(patients):

    mask = patients == patient

    print(
        patient,
        "| Total:", int(np.sum(mask)),
        "| Seizure:", int(np.sum(y[mask] == 1)),
        "| Non-seizure:", int(np.sum(y[mask] == 0))
    )

print("\nAll expanded dataset files saved successfully!")
