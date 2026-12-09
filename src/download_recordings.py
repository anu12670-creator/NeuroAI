import os
import requests

# EEG dataset download settings
BASE_URL = "https://physionet.org/files/chbmit/1.0.0/chb03/"
OUTPUT_DIR = "data/raw"

# Recordings containing seizures
recordings = [
    "chb03_01.edf",
    "chb03_02.edf",
    "chb03_03.edf",
    "chb03_04.edf",
    "chb03_34.edf",
    "chb03_35.edf",
    "chb03_36.edf"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

for filename in recordings:

    file_path = os.path.join(OUTPUT_DIR, filename)

    if os.path.exists(file_path):
        print(f"Already downloaded: {filename}")
        continue

    url = BASE_URL + filename

    print(f"\nDownloading: {filename}")

    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()

        with open(file_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

        print(f"Download completed: {filename}")

    except Exception as error:
        print(f"Download failed: {filename}")
        print(error)

print("\nAll download tasks finished!")