
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load testing data
X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

# Convert EEG shape for CNN
X_test = np.transpose(X_test, (0, 2, 1))

# Load trained CNN model
model = load_model("models/neuroai_cnn.keras")

# Generate predictions
predictions = model.predict(X_test, verbose=0)

# Convert probabilities into classes
y_pred = (predictions >= 0.5).astype(int).flatten()

# Display results
print("\n========== NEUROAI EVALUATION ==========")

print("\nPredicted probabilities:")
print(predictions.flatten())

print("\nActual labels:")
print(y_test)

print("\nPredicted labels:")
print(y_pred)

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Non-Seizure", "Seizure"],
    zero_division=0
))

print("\nEvaluation completed!")
