
import numpy as np
import os
from cnn_model import build_cnn_model

# Load training data
X_train = np.load("data/processed/X_train.npy")
y_train = np.load("data/processed/y_train.npy")

# Load testing data
X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

# Convert EEG shape for CNN
X_train = np.transpose(X_train, (0, 2, 1))
X_test = np.transpose(X_test, (0, 2, 1))

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Build CNN model
model = build_cnn_model()

# Train model
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=10,
    batch_size=2,
    verbose=1
)

# Save trained model
os.makedirs("models", exist_ok=True)
model.save("models/neuroai_cnn.keras")

print("\nCNN training completed!")
print("Model saved successfully!")
