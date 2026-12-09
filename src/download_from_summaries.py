
import os
import re
import requests
from urllib.parse import quote

SUMMARY_DIR = "data/raw"
OUTPUT_DIR = "data/raw"
BASE_URL = "https://physionet.org/files/chbmit/1.0.0"

os.makedirs(OUTPUT_DIR, exist_ok=True)

session = requests.Session()
unique_downloads = {}

print("\n========== EEG TIMING VERIFICATION ==========\n")

# Read original summary files
for patient_number in range(4, 11):

    patient = f"chb{patient_number:02d}"
    summary_path = os.path.join(
        SUMMARY_DIR,
        f"{patient}-summary.txt"
    )

    if not os.path.exists(summary_path):
        print(f"SUMMARY MISSING: {patient}")
        continue

    with open(summary_path, "r", encoding="utf-8",
              errors="replace") as file:
        content = file.read()

    sections = re.split(r"(?=File Name:)", content)

    for section in sections:

        filename_match = re.search(
            r"File Name:\s*(\S+)", section
        )

        count_match = re.search(
            r"Number of Seizures in File:\s*(\d+)",
            section
        )

        if not filename_match or not count_match:
            continue

        filename = filename_match.group(1)
        count = int(count_match.group(1))

        if count == 0:
            continue

        intervals = re.findall(
            r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds"
            r".*?Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds",
            section,
            re.DOTALL
        )

        if len(intervals) != count:
            print(
                f"TIMING MISMATCH: {filename} "
                f"({len(intervals)}/{count})"
            )
            continue

        valid = True

        for start, end in intervals:
            if int(start) >= int(end):
                valid = False

        if not valid:
            print(f"INVALID TIMING: {filename}")
            continue

        if filename in unique_downloads:
            print(f"DUPLICATE: {filename}")
            continue

        unique_downloads[filename] = (
            patient, filename, intervals
        )

# Save clean timing file
timing_path = os.path.join(
    OUTPUT_DIR, "verified_seizure_timings.txt"
)

with open(timing_path, "w", encoding="utf-8") as file:

    for patient, filename, intervals in unique_downloads.values():

        file.write(f"{patient} | {filename}\n")

        for start, end in intervals:
            file.write(
                f"Seizure: {start} - {end} seconds\n"
            )

# Validate existing recordings without downloading again
missing = []
existing = 0

for patient, filename, intervals in unique_downloads.values():

    file_path = os.path.join(OUTPUT_DIR, filename)

    if os.path.isfile(file_path) and os.path.getsize(file_path) > 0:
        existing += 1
    else:
        missing.append((patient, filename))

print("\n========== VERIFICATION SUMMARY ==========")
print("Verified timing recordings:", len(unique_downloads))
print("Existing EDF files:", existing)
print("Missing EDF files:", len(missing))

for patient, filename in missing:
    print("MISSING:", filename)

print("\nTiming file regenerated successfully.")
print("No EDF files were downloaded or deleted.")
