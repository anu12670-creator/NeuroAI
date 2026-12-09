from pathlib import Path

file_path = Path("data/raw/chb01_03.edf.seizures")

with open(file_path, "rb") as file:
    data = file.read()

print("Annotation file size:", len(data), "bytes")
print("First 100 bytes:", data[:100])
print("Annotation file contents:")
print(data.decode("utf-8", errors="replace"))