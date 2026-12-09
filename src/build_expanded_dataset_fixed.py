
import os
import re
import shutil
import tempfile
import numpy as np
import mne

# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

RAW_DIR = "data/raw"
OUTPUT_DIR = "data/processed/expanded_dataset_v2"

TIMING_FILE = os.path.join(
    RAW_DIR,
    "verified_seizure_timings.txt"
)

WINDOW_SECONDS = 10
EXPECTED_NEW_RECORDINGS = 33
EXPECTED_NEW_EVENTS = 38
EXPECTED_CHANNELS = 23
EXPECTED_SFREQ = 256

WINDOW_SIZE = WINDOW_SECONDS * EXPECTED_SFREQ

# ==========================================
# 2. ORIGINAL CHB01-CHB03 TIMINGS
# ==========================================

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

# ==========================================
# 3. READ CHB04-CHB10 SEIZURE TIMINGS
# ==========================================

if not os.path.exists(TIMING_FILE):
    raise FileNotFoundError(TIMING_FILE)

with open(TIMING_FILE, "r", encoding="utf-8") as file:
    content = file.read()

content = content.replace("–", "-").replace("—", "-")

pattern = re.compile(
    r"(chb\d{2}_[\w.+-]+\.edf)"
    r"(.*?)(?=chb\d{2}_[\w.+-]+\.edf|$)",
    re.IGNORECASE | re.DOTALL
)

new_recordings = {}

for match in pattern.finditer(content):

    filename = match.group(1)
    section = match.group(2)

    matches = re.findall(
        r"Seizure:\s*(\d+)\s*-?\s*(\d+)\s*seconds",
        section,
        re.IGNORECASE
    )

    intervals = []

    for start_text, end_text in matches:

        start = int(start_text)
        end = int(end_text)

        if start >= end:
            raise ValueError(
                f"Invalid interval in {filename}: "
                f"{start}-{end}"
            )

        intervals.append((start, end))

    if filename in new_recordings:
        raise RuntimeError(
            f"Duplicate recording: {filename}"
        )

    new_recordings[filename] = intervals

event_count = sum(
    len(intervals)
    for intervals in new_recordings.values()
)

print("New recordings found:", len(new_recordings))
print("New seizure events found:", event_count)

if len(new_recordings) != EXPECTED_NEW_RECORDINGS:
    raise RuntimeError(
        f"Expected {EXPECTED_NEW_RECORDINGS} recordings, "
        f"found {len(new_recordings)}"
    )

if event_count != EXPECTED_NEW_EVENTS:
    raise RuntimeError(
        f"Expected {EXPECTED_NEW_EVENTS} events, "
        f"found {event_count}"
    )

if any(not intervals for intervals in new_recordings.values()):
    raise RuntimeError(
        "A recording has no seizure intervals."
    )

# Add new recordings
recordings.update(new_recordings)

print("\nTotal selected recordings:", len(recordings))

# ==========================================
# 4. CHECK ALL EDF FILES
# ==========================================

missing_files = [
    filename
    for filename in recordings
    if not os.path.exists(
        os.path.join(RAW_DIR, filename)
    )
]

if missing_files:
    raise FileNotFoundError(
        "Missing EDF files: " + ", ".join(missing_files)
    )

# ==========================================
# 5. CHECK OUTPUT FOLDER
# ==========================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

output_files = [
    "X.npy",
    "y.npy",
    "patients.npy",
    "recordings.npy"
]

for name in output_files:
    if os.path.exists(os.path.join(OUTPUT_DIR, name)):
        raise FileExistsError(
            f"{name} already exists in expanded_dataset_v2. "
            "Inspect the existing output before continuing."
        )

# ==========================================
# 6. EEG CHANNEL SELECTION FUNCTION
# ==========================================

def load_eeg_recording(file_path, preload):

    raw = mne.io.read_raw_edf(
        file_path,
        preload=preload,
        verbose=False
    )

    # Remove auxiliary channels before selecting the 23 scalp EEG channels.
    exclude_channels = [
        name for name in raw.ch_names
        if name.strip().upper() in ["ECG", "VNS"]
    ]

    if exclude_channels:
        raw.drop_channels(exclude_channels)

    raw.pick("eeg")

    return raw


# ==========================================
# 7. FIRST PASS: VALIDATE AND COUNT WINDOWS
# ==========================================

print("\n================================")
print("FIRST PASS: CHECKING RECORDINGS")
print("================================")

window_counts = {}
reference_channels = None
total_windows = 0

for filename, seizure_intervals in recordings.items():

    file_path = os.path.join(RAW_DIR, filename)

    print("Checking:", filename)

    raw = load_eeg_recording(
        file_path,
        preload=False
    )

    channel_names = list(raw.ch_names)
    sfreq = float(raw.info["sfreq"])

    if len(channel_names) != EXPECTED_CHANNELS:
        raw.close()
        raise RuntimeError(
            f"{filename}: Expected 23 EEG channels, "
            f"found {len(channel_names)}"
        )

    if not np.isclose(sfreq, EXPECTED_SFREQ):
        raw.close()
        raise RuntimeError(
            f"{filename}: Expected 256 Hz, found {sfreq} Hz"
        )

    if reference_channels is None:
        reference_channels = channel_names

    elif channel_names != reference_channels:
        raw.close()
        raise RuntimeError(
            f"Channel order mismatch in {filename}. "
            "Stopping to protect dataset consistency."
        )

    number_of_windows = raw.n_times // WINDOW_SIZE

    if number_of_windows == 0:
        raw.close()
        raise RuntimeError(
            f"No complete 10-second windows in {filename}"
        )

    window_counts[filename] = number_of_windows

    total_windows += number_of_windows

    raw.close()

print("\nAll recordings passed channel validation.")
print("Total recordings:", len(recordings))
print("Total windows planned:", total_windows)

# ==========================================
# 8. SECOND PASS: CREATE DATASET
# ==========================================

print("\n================================")
print("SECOND PASS: CREATING DATASET")
print("================================")

temp_dir = tempfile.mkdtemp(
    prefix="neuroai_build_",
    dir=OUTPUT_DIR
)

temp_paths = {
    "X": os.path.join(temp_dir, "X.npy"),
    "y": os.path.join(temp_dir, "y.npy"),
    "patients": os.path.join(temp_dir, "patients.npy"),
    "recordings": os.path.join(temp_dir, "recordings.npy")
}

memmaps = []

try:

    # Create disk-backed arrays.
    # This avoids storing the entire EEG dataset in RAM.

    X = np.lib.format.open_memmap(
        temp_paths["X"],
        mode="w+",
        dtype=np.float32,
        shape=(
            total_windows,
            EXPECTED_CHANNELS,
            WINDOW_SIZE
        )
    )

    y = np.lib.format.open_memmap(
        temp_paths["y"],
        mode="w+",
        dtype=np.int64,
        shape=(total_windows,)
    )

    patients = np.lib.format.open_memmap(
        temp_paths["patients"],
        mode="w+",
        dtype="<U5",
        shape=(total_windows,)
    )

    recording_names = np.lib.format.open_memmap(
        temp_paths["recordings"],
        mode="w+",
        dtype="<U32",
        shape=(total_windows,)
    )

    memmaps = [X, y, patients, recording_names]

    cursor = 0

    # Process every recording

    for filename, seizure_intervals in recordings.items():

        file_path = os.path.join(RAW_DIR, filename)

        print("\nLoading:", filename)

        raw = load_eeg_recording(
            file_path,
            preload=True
        )

        channel_names = list(raw.ch_names)

        if channel_names != reference_channels:
            raw.close()
            raise RuntimeError(
                f"Channel order changed during processing: {filename}"
            )

        if not np.isclose(
            float(raw.info["sfreq"]),
            EXPECTED_SFREQ
        ):
            raw.close()
            raise RuntimeError(
                f"Sampling rate changed: {filename}"
            )

        data = raw.get_data()

        number_of_windows = window_counts[filename]

        usable_samples = number_of_windows * WINDOW_SIZE

        # Create non-overlapping windows.
        # Result shape: (windows, 23 channels, 2560 samples)

        windows = (
            data[:, :usable_samples]
            .reshape(
                EXPECTED_CHANNELS,
                number_of_windows,
                WINDOW_SIZE
            )
            .transpose(1, 0, 2)
        )

        # Generate seizure labels using interval overlap.

        starts = (
            np.arange(number_of_windows) * WINDOW_SECONDS
        )

        ends = starts + WINDOW_SECONDS

        labels = np.zeros(
            number_of_windows,
            dtype=np.int64
        )

        for seizure_start, seizure_end in seizure_intervals:

            overlap = (
                (starts < seizure_end)
                & (ends > seizure_start)
            )

            labels[overlap] = 1

        next_cursor = cursor + number_of_windows

        # Write directly to disk-backed arrays.

        X[cursor:next_cursor] = windows.astype(
            np.float32,
            copy=False
        )

        y[cursor:next_cursor] = labels

        patients[cursor:next_cursor] = filename[:5]

        recording_names[cursor:next_cursor] = filename

        cursor = next_cursor

        raw.close()

        print(
            f"Finished: {filename} | "
            f"Windows: {number_of_windows} | "
            f"Seizure windows: {int(np.sum(labels == 1))}"
        )

    # ======================================
    # 9. FINAL DATASET VALIDATION
    # ======================================

    if cursor != total_windows:
        raise RuntimeError(
            f"Expected {total_windows} windows, created {cursor}"
        )

    if X.shape != (
        total_windows,
        EXPECTED_CHANNELS,
        WINDOW_SIZE
    ):
        raise RuntimeError(
            f"Unexpected dataset shape: {X.shape}"
        )

    if not np.all(np.isin(y, [0, 1])):
        raise RuntimeError("Invalid labels detected.")

    # Calculate patient statistics before saving.

    patient_stats = {}

    for patient in np.unique(patients):

        mask = patients == patient

        patient_stats[str(patient)] = (
            int(np.sum(mask)),
            int(np.sum(y[mask] == 1)),
            int(np.sum(y[mask] == 0))
        )

    total_seizure_windows = int(np.sum(y == 1))
    total_non_seizure_windows = int(np.sum(y == 0))

    # Flush data to disk.

    for array in memmaps:
        array.flush()

    # Release memory-mapped files before moving them.

    del X
    del y
    del patients
    del recording_names

    memmaps.clear()

    # Move completed files into final output folder.

    for name in output_files:

        source = os.path.join(temp_dir, name)
        destination = os.path.join(OUTPUT_DIR, name)

        os.replace(source, destination)

    shutil.rmtree(temp_dir)

    # ======================================
    # 10. DISPLAY RESULTS
    # ======================================

    print("\n================================")
    print("DATASET CREATION COMPLETED")
    print("================================")

    print("Total recordings:", len(recordings))
    print("Total windows:", total_windows)
    print("Seizure windows:", total_seizure_windows)
    print("Non-seizure windows:", total_non_seizure_windows)

    print(
        "Dataset shape:",
        (
            total_windows,
            EXPECTED_CHANNELS,
            WINDOW_SIZE
        )
    )

    print("\nPatient distribution:")

    for patient, stats in sorted(patient_stats.items()):

        total, seizure, non_seizure = stats

        print(
            patient,
            "| Total:", total,
            "| Seizure:", seizure,
            "| Non-seizure:", non_seizure
        )

    print("\nSaved files:")

    for name in output_files:
        print(os.path.join(OUTPUT_DIR, name))

    print("\nAll dataset files saved successfully!")

except Exception:

    for array in memmaps:
        try:
            array.flush()
        except Exception:
            pass

    memmaps.clear()

    shutil.rmtree(temp_dir, ignore_errors=True)

    raise
