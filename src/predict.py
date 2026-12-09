
import numpy as np
from tensorflow.keras.models import load_model

# Load trained CNN model
model = load_model("models/neuroai_cnn.keras")

# Load normalized EEG data
X = np.load("data/processed/X_normalized.npy")

# Convert shape to (samples, time, channels)
X = np.transpose(X, (0, 2, 1))

# Select one EEG window for testing
sample = X[0:1]

# Generate prediction
prediction = model.predict(sample, verbose=0)

probability = float(prediction[0][0])

print("\n========== NeuroAI Prediction ==========")

print("Seizure-class probability:", round(probability, 4))

if probability >= 0.5:
    print("Predicted class: 1")
else:
    print("Predicted class: 0")

print("========================================")
