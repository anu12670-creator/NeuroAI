
import os
import re
import glob

SUMMARY_DIR = "data/raw"

print("\n========== SEIZURE SCANNER ==========\n")

summary_files = sorted(
    glob.glob(os.path.join(SUMMARY_DIR, "chb*-summary.txt"))
)

total_patients = 0
total_seizure_recordings = 0
total_seizures = 0

for summary_file in summary_files:

    patient = os.path.basename(summary_file).split("-")[0]
    total_patients += 1

    with open(summary_file, "r", encoding="utf-8", errors="replace") as file:
        content = file.read()

    print(f"\nPatient: {patient}")

    sections = re.split(r"(?=File Name:)", content)
    patient_recordings = 0

    for section in sections:

        filename_match = re.search(r"File Name:\s*(\S+)", section)

        if not filename_match:
            continue

        filename = filename_match.group(1)

        count_match = re.search(
            r"Number of Seizures in File:\s*(\d+)",
            section
        )

        if not count_match:
            continue

        seizure_count = int(count_match.group(1))

        if seizure_count == 0:
            continue

        intervals = re.findall(
            r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds"
            r".*?Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds",
            section,
            re.DOTALL
        )

        print(f"\n  Recording: {filename}")

        for start, end in intervals:
            print(f"  Seizure: {start} - {end} seconds")
            total_seizures += 1

        if len(intervals) != seizure_count:
            print(
                f"  WARNING: Expected {seizure_count} events, "
                f"but found {len(intervals)}"
            )

        total_seizure_recordings += 1
        patient_recordings += 1

    print("  Seizure recordings:", patient_recordings)

print("\n========== SCAN COMPLETED ==========")
print("Summary files scanned:", total_patients)
print("Recordings containing seizures:", total_seizure_recordings)
print("Total seizure events found:", total_seizures)
