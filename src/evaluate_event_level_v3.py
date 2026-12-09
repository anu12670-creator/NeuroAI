
import os
import numpy as np
import pandas as pd

# ==========================================
# NEUROAI V3 - CORRECTED EVENT LEVEL EVALUATION
# ==========================================

BASE = "data/processed/expanded_dataset_v3"
PREDICTION_FILE = "results/neuroai_v3_test_predictions.csv"
OUTPUT_DIR = "results"

WINDOW_SECONDS = 10
THRESHOLD = 0.457948

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# ORIGINAL CHB-MIT SEIZURE ANNOTATIONS
# ==========================================

SEIZURES = {
    "chb05_06.edf": [(417, 532)],
    "chb05_13.edf": [(1086, 1196)],
    "chb05_16.edf": [(2317, 2413)],
    "chb05_17.edf": [(2451, 2571)],
    "chb05_22.edf": [(2348, 2465)],

    # Previously missing seizure annotation
    "chb08_05.edf": [(2856, 3046)],

    "chb08_13.edf": [(2417, 2577)],
    "chb08_21.edf": [(2083, 2347)],
}

print("Loading V3 test predictions...")

pred = pd.read_csv(PREDICTION_FILE)

split = np.load(os.path.join(BASE, "patient_split_indices.npz"))
recordings = np.load(os.path.join(BASE, "recordings.npy"))
patients = np.load(os.path.join(BASE, "patients.npy"))

test_idx = split["test_idx"]

# ==========================================
# VALIDATE DATA ALIGNMENT
# ==========================================

if len(pred) != len(test_idx):
    raise ValueError("Prediction count does not match test indices.")

if not np.array_equal(
    pred["patient"].astype(str).values,
    patients[test_idx]
):
    raise ValueError("Patient alignment failed.")

if not np.array_equal(
    pred["actual_label"].to_numpy(),
    np.load(os.path.join(BASE, "y.npy"))[test_idx]
):
    raise ValueError("Actual-label alignment failed.")

data = pred.copy()
data["recording"] = recordings[test_idx]

# Preserve original order within each recording
data["window_number"] = data.groupby(
    "recording", sort=False
).cumcount()

data["start_seconds"] = (
    data["window_number"] * WINDOW_SECONDS
)

data["end_seconds"] = (
    data["start_seconds"] + WINDOW_SECONDS
)

print("Prediction and label alignment verified.")

# ==========================================
# VALIDATE ANNOTATIONS
# ==========================================

available_recordings = set(data["recording"].unique())

missing_recordings = (
    set(SEIZURES.keys()) - available_recordings
)

if missing_recordings:
    raise ValueError(
        f"Annotated recordings missing from test data: {missing_recordings}"
    )

print("All annotated seizure recordings found.")

# ==========================================
# EVENT-LEVEL EVALUATION
# ==========================================

all_alarms = []
all_events = []
recording_results = []

for recording, group in data.groupby("recording", sort=False):

    group = group.reset_index(drop=True)

    actual_duration = len(group) * WINDOW_SECONDS

    positive = (
        group["predicted_label"].to_numpy() == 1
    )

    # Find consecutive positive prediction windows
    starts = np.where(
        positive & ~np.r_[False, positive[:-1]]
    )[0]

    ends = np.where(
        positive & ~np.r_[positive[1:], False]
    )[0]

    alarms = []

    for start, end in zip(starts, ends):

        alarm_start = start * WINDOW_SECONDS
        alarm_end = (end + 1) * WINDOW_SECONDS

        alarms.append({
            "recording": recording,
            "alarm_start_seconds": alarm_start,
            "alarm_end_seconds": alarm_end,
            "duration_seconds": alarm_end - alarm_start
        })

    seizure_events = SEIZURES.get(recording, [])

    detected_events = 0

    # ======================================
    # CHECK EACH ANNOTATED SEIZURE EVENT
    # ======================================

    for event_number, (seizure_start, seizure_end) in enumerate(
        seizure_events, start=1
    ):

        overlapping = [
            alarm for alarm in alarms
            if alarm["alarm_start_seconds"] < seizure_end
            and alarm["alarm_end_seconds"] > seizure_start
        ]

        detected = len(overlapping) > 0

        detection_delay = None

        if detected:

            first_alarm = min(
                overlapping,
                key=lambda x: x["alarm_start_seconds"]
            )

            detection_delay = (
                first_alarm["alarm_start_seconds"] - seizure_start
            )

            detected_events += 1

        all_events.append({
            "recording": recording,
            "event_number": event_number,
            "seizure_start_seconds": seizure_start,
            "seizure_end_seconds": seizure_end,
            "detected": detected,
            "detection_delay_seconds": detection_delay
        })

    # ======================================
    # CLASSIFY ALARM EPISODES
    # ======================================

    false_alarms = []

    for alarm in alarms:

        overlaps_seizure = any(
            alarm["alarm_start_seconds"] < seizure_end
            and alarm["alarm_end_seconds"] > seizure_start
            for seizure_start, seizure_end in seizure_events
        )

        alarm["false_alarm"] = not overlaps_seizure

        all_alarms.append(alarm)

        if not overlaps_seizure:
            false_alarms.append(alarm)

    recording_hours = actual_duration / 3600

    false_alarm_rate = (
        len(false_alarms) / recording_hours
        if recording_hours > 0 else 0
    )

    recording_results.append({
        "recording": recording,
        "patient": group["patient"].iloc[0],
        "duration_hours": recording_hours,
        "actual_seizure_events": len(seizure_events),
        "detected_seizure_events": detected_events,
        "missed_seizure_events": (
            len(seizure_events) - detected_events
        ),
        "alarm_episodes": len(alarms),
        "false_alarm_episodes": len(false_alarms),
        "false_alarms_per_hour": false_alarm_rate
    })

# ==========================================
# SAVE RESULTS
# ==========================================

event_df = pd.DataFrame(all_events)
alarm_df = pd.DataFrame(all_alarms)
recording_df = pd.DataFrame(recording_results)

event_df.to_csv(
    os.path.join(OUTPUT_DIR, "v3_event_level_events.csv"),
    index=False
)

alarm_df.to_csv(
    os.path.join(OUTPUT_DIR, "v3_event_level_alarms.csv"),
    index=False
)

recording_df.to_csv(
    os.path.join(OUTPUT_DIR, "v3_event_level_recordings.csv"),
    index=False
)

# ==========================================
# OVERALL METRICS
# ==========================================

total_events = len(event_df)

detected_events = int(
    event_df["detected"].sum()
)

total_hours = recording_df["duration_hours"].sum()

total_false_alarms = int(
    recording_df["false_alarm_episodes"].sum()
)

total_alarm_episodes = len(alarm_df)

event_sensitivity = (
    detected_events / total_events
    if total_events else 0
)

false_alarms_per_hour = (
    total_false_alarms / total_hours
    if total_hours else 0
)

# ==========================================
# PRINT RESULTS
# ==========================================

print("\n===================================")
print("NEUROAI V3 CORRECTED EVENT EVALUATION")
print("===================================")

print("Test recordings:", len(recording_df))
print("Total test windows:", len(data))
print("Total recording hours:", round(total_hours, 3))

print("\nSEIZURE EVENT RESULTS")

print("Actual seizure events:", total_events)
print("Detected seizure events:", detected_events)
print("Missed seizure events:", total_events - detected_events)

print(
    "Event sensitivity:",
    round(event_sensitivity * 100, 2), "%"
)

print("\nALARM RESULTS")

print("Total alarm episodes:", total_alarm_episodes)
print("False alarm episodes:", total_false_alarms)

print(
    "False alarms per hour:",
    round(false_alarms_per_hour, 3)
)

print("\nEVENT-BY-EVENT RESULTS")
print(event_df.to_string(index=False))

print("\nRECORDING-WISE RESULTS")
print(recording_df.to_string(index=False))

print("\nPATIENT-WISE RESULTS")

patient_results = recording_df.groupby("patient").agg({
    "duration_hours": "sum",
    "actual_seizure_events": "sum",
    "detected_seizure_events": "sum",
    "missed_seizure_events": "sum",
    "alarm_episodes": "sum",
    "false_alarm_episodes": "sum"
})

print(patient_results.to_string())

print("\nSaved files:")
print("results/v3_event_level_events.csv")
print("results/v3_event_level_alarms.csv")
print("results/v3_event_level_recordings.csv")

print("\nEVALUATION FINISHED")
