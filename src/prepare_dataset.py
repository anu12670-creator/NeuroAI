
import numpy as np
from sklearn.model_selection import train_test_split

# Load normalized EEG data
X = np.load("data/processed/X_normalized.npy")
y = np.load("data/processed/y_windows.npy")

# Convert labels to integers
y = y.astype(int)

# Split into training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Save datasets
np.save("data/processed/X_train.npy", X_train)
np.save("data/processed/X_test.npy", X_test)
np.save("data/processed/y_train.npy", y_train)
np.save("data/processed/y_test.npy", y_test)

print("Dataset preparation completed!")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)
