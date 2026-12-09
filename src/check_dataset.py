import numpy as np

folder = "data/processed/new_dataset/"

X = np.load(folder + "X.npy")
y = np.load(folder + "y.npy")
patients = np.load(folder + "patients.npy")
recordings = np.load(folder + "recordings.npy")

print("Total windows:", len(X))
print("\nPatient distribution:")

for patient in np.unique(patients):
    mask = patients == patient
    print(
        patient,
        "| Total:", np.sum(mask),
        "| Seizure:", np.sum(y[mask] == 1),
        "| Non-seizure:", np.sum(y[mask] == 0)
    )

print("\nRecording distribution:")

for recording in np.unique(recordings):
    mask = recordings == recording
    print(
        recording,
        "| Total:", np.sum(mask),
        "| Seizure:", np.sum(y[mask] == 1),
        "| Non-seizure:", np.sum(y[mask] == 0)
    )