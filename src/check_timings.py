
import re
import os

file_path = "data/raw/verified_seizure_timings.txt"

with open(file_path, "r", encoding="utf-8") as f:
    content = f.read()

# Normalize different dash characters
content = content.replace("–", "-").replace("—", "-")

# Extract filename and its following seizure timings
pattern = re.compile(
    r"(chb\d{2}_[\w.+-]+\.edf)"
    r"(.*?)(?=chb\d{2}_[\w.+-]+\.edf|$)",
    re.IGNORECASE | re.DOTALL
)

recordings = {}

for match in pattern.finditer(content):
    filename = match.group(1)
    section = match.group(2)

    timings = re.findall(
        r"Seizure:\s*(\d+)\s*-?\s*(\d+)\s*seconds",
        section,
        re.IGNORECASE
    )

    recordings[filename] = [
        (int(start), int(end))
        for start, end in timings
    ]

total = sum(len(v) for v in recordings.values())

print("\nRecordings found:", len(recordings))
print("Seizure events found:", total)

for filename, intervals in recordings.items():
    print(filename, intervals)

print("\nEVENT COUNT BY PATIENT")

for patient in range(4, 11):
    prefix = f"chb{patient:02d}_"

    count = sum(
        len(intervals)
        for name, intervals in recordings.items()
        if name.startswith(prefix)
    )

    print(f"CHB{patient:02d}: {count} events")