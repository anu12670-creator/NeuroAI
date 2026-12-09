import pandas as pd

FILE = "results/v3_event_level_alarms.csv"

df = pd.read_csv(FILE)

recording = "chb05_22.edf"
seizure_start = 2348
seizure_end = 2465

x = df[df["recording"] == recording].copy()

overlap = x[
    (x["alarm_start_seconds"] < seizure_end) &
    (x["alarm_end_seconds"] > seizure_start)
]

print("\nCHB05_22 ALARM INVESTIGATION")
print("Annotated seizure:", seizure_start, "-", seizure_end)

print("\nOverlapping alarm episodes:")
print(overlap.to_string(index=False))

print("\nTotal overlapping alarms:", len(overlap))

if len(overlap):
    print(
        "\nFirst alarm starts:",
        overlap["alarm_start_seconds"].min(),
        "seconds"
    )

    print(
        "First alarm starts before seizure:",
        seizure_start - overlap["alarm_start_seconds"].min(),
        "seconds"
    )