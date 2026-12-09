
import pandas as pd

ALARM_FILE = "results/v3_event_level_alarms.csv"
OUTPUT_FILE = "results/v3_event_level_strict_events.csv"

SEIZURES = {
    "chb05_06.edf": [(417, 532)],
    "chb05_13.edf": [(1086, 1196)],
    "chb05_16.edf": [(2317, 2413)],
    "chb05_17.edf": [(2451, 2571)],
    "chb05_22.edf": [(2348, 2465)],
    "chb08_05.edf": [(2856, 3046)],
    "chb08_13.edf": [(2417, 2577)],
    "chb08_21.edf": [(2083, 2347)],
}

PRE_ONSET_TOLERANCE = 60

alarms = pd.read_csv(ALARM_FILE)
results = []

for recording, events in SEIZURES.items():
    recording_alarms = alarms[
        alarms["recording"] == recording
    ].copy()

    for event_number, (start, end) in enumerate(events, 1):
        overlapping = recording_alarms[
            (recording_alarms["alarm_start_seconds"] < end) &
            (recording_alarms["alarm_end_seconds"] > start)
        ]

        valid = overlapping[
            overlapping["alarm_start_seconds"] >=
            start - PRE_ONSET_TOLERANCE
        ]

        if len(valid):
            first_alarm = valid.sort_values(
                "alarm_start_seconds"
            ).iloc[0]

            detected = True
            alarm_start = first_alarm["alarm_start_seconds"]
            delay = alarm_start - start
        else:
            detected = False
            alarm_start = None
            delay = None

        results.append({
            "recording": recording,
            "event_number": event_number,
            "seizure_start_seconds": start,
            "seizure_end_seconds": end,
            "overlapping_alarms": len(overlapping),
            "valid_alarms": len(valid),
            "detected_strict": detected,
            "first_valid_alarm_seconds": alarm_start,
            "detection_delay_seconds": delay,
        })

df = pd.DataFrame(results)
df.to_csv(OUTPUT_FILE, index=False)

print("\nSTRICT EVENT-LEVEL EVALUATION")
print("Pre-onset tolerance:", PRE_ONSET_TOLERANCE, "seconds")
print("\n", df.to_string(index=False))

print("\nSUMMARY")
print("Actual seizure events:", len(df))
print("Strictly detected:", int(df["detected_strict"].sum()))
print("Missed:", int((~df["detected_strict"]).sum()))
print(
    "Strict event sensitivity:",
    round(df["detected_strict"].mean() * 100, 2), "%"
)

print("\nSaved:", OUTPUT_FILE)
