
import os
import csv
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.utils import Sequence

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = "data/processed/expanded_dataset_v2/"
MODEL_DIR = "models/"

BATCH_SIZE = 32
EPOCHS = 20
RANDOM_SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Enable GPU memory growth if a GPU is available
for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass

print("\nNEUROAI CNN TRAINING")
print("=" * 50)

# ==========================================
# 2. LOAD DATA USING MEMORY MAPPING
# ==========================================

print("\nLoading EEG dataset...")

X = np.load(DATA_DIR + "X.npy", mmap_mode="r")
y = np.load(DATA_DIR + "y.npy")

patients = np.load(DATA_DIR + "patients.npy")

split = np.load(DATA_DIR + "patient_split_indices.npz")

train_idx = split["train_idx"]
val_idx = split["val_idx"]
test_idx = split["test_idx"]

print("EEG shape:", X.shape)
print("Training windows:", len(train_idx))
print("Validation windows:", len(val_idx))
print("Testing windows:", len(test_idx))

assert X.shape[1:] == (23, 2560), "Unexpected EEG shape!"
assert len(y) == len(X), "X and y sizes do not match!"
assert len(patients) == len(X), "Patient array mismatch!"

# Confirm no patient overlap
train_patients = set(patients[train_idx])
val_patients = set(patients[val_idx])
test_patients = set(patients[test_idx])

assert train_patients.isdisjoint(val_patients)
assert train_patients.isdisjoint(test_patients)
assert val_patients.isdisjoint(test_patients)

print("\nPatient separation verified!")

# ==========================================
# 3. CHECK CLASS DISTRIBUTION
# ==========================================

train_labels, train_counts = np.unique(
    y[train_idx], return_counts=True
)

val_labels, val_counts = np.unique(
    y[val_idx], return_counts=True
)

print("\nTraining labels:", dict(zip(train_labels, train_counts)))
print("Validation labels:", dict(zip(val_labels, val_counts)))

if len(train_labels) != 2 or len(val_labels) != 2:
    raise ValueError("Both classes must exist in train and validation!")

# ==========================================
# 4. CALCULATE TRAINING NORMALIZATION
# ==========================================

print("\nCalculating channel-wise normalization...")

channel_sum = np.zeros(23, dtype=np.float64)
channel_sq_sum = np.zeros(23, dtype=np.float64)
total_values = 0

for start in range(0, len(train_idx), BATCH_SIZE):

    batch_ids = train_idx[start:start + BATCH_SIZE]

    batch = np.asarray(X[batch_ids], dtype=np.float64)

    if not np.isfinite(batch).all():
        raise ValueError("Non-finite EEG values detected!")

    channel_sum += batch.sum(axis=(0, 2))
    channel_sq_sum += np.square(batch).sum(axis=(0, 2))

    total_values += batch.shape[0] * batch.shape[2]

    if start % (BATCH_SIZE * 100) == 0:
        print("Normalization progress:", start, "/", len(train_idx))

channel_mean = channel_sum / total_values

channel_variance = (
    channel_sq_sum / total_values
    - np.square(channel_mean)
)

channel_std = np.sqrt(np.maximum(channel_variance, 1e-8))

np.savez(
    MODEL_DIR + "neuroai_normalization.npz",
    mean=channel_mean,
    std=channel_std
)

print("Normalization saved!")

# ==========================================
# 5. CREATE MEMORY-EFFICIENT DATA GENERATOR
# ==========================================

class EEGSequence(Sequence):

    def __init__(self, indices, shuffle=False):
        super().__init__()

        self.indices = np.array(indices)
        self.shuffle = shuffle
        self.order = np.arange(len(self.indices))

        if self.shuffle:
            np.random.shuffle(self.order)

    def __len__(self):
        return int(np.ceil(len(self.indices) / BATCH_SIZE))

    def __getitem__(self, index):

        positions = self.order[
            index * BATCH_SIZE:(index + 1) * BATCH_SIZE
        ]

        batch_ids = self.indices[positions]

        batch_X = np.asarray(X[batch_ids], dtype=np.float32)

        # Convert (batch, 23, 2560)
        # into (batch, 2560, 23)
        batch_X = np.transpose(batch_X, (0, 2, 1))

        # Normalize each EEG channel
        batch_X = (
            batch_X - channel_mean.astype(np.float32).reshape(1, 1, 23)
        ) / channel_std.astype(np.float32).reshape(1, 1, 23)

        batch_y = y[batch_ids].astype(np.float32).reshape(-1, 1)

        return batch_X, batch_y

    def on_epoch_end(self):

        if self.shuffle:
            np.random.shuffle(self.order)


train_data = EEGSequence(train_idx, shuffle=True)
val_data = EEGSequence(val_idx, shuffle=False)

print("\nEEG generators created!")

# ==========================================
# 6. CALCULATE CLASS WEIGHTS
# ==========================================

counts = np.bincount(y[train_idx].astype(int), minlength=2)

if np.any(counts == 0):
    raise ValueError("Training data is missing a class!")

total = counts.sum()

class_weights = {
    0: total / (2.0 * counts[0]),
    1: total / (2.0 * counts[1])
}

print("\nClass weights:", class_weights)

# ==========================================
# 7. BUILD CNN MODEL
# ==========================================

print("\nBuilding CNN model...")

model = models.Sequential([

    layers.Input(shape=(2560, 23)),

    layers.Conv1D(32, 5, activation="relu"),
    layers.MaxPooling1D(2),

    layers.Conv1D(64, 5, activation="relu"),
    layers.MaxPooling1D(2),

    layers.Conv1D(128, 3, activation="relu"),

    layers.GlobalAveragePooling1D(),

    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),

    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="roc_auc"),
        tf.keras.metrics.AUC(name="pr_auc", curve="PR")
    ]
)

model.summary()

# ==========================================
# 8. TRAINING CALLBACKS
# ==========================================

best_model_path = MODEL_DIR + "neuroai_best.keras"

checkpoint = callbacks.ModelCheckpoint(
    best_model_path,
    monitor="val_pr_auc",
    mode="max",
    save_best_only=True,
    verbose=1
)

early_stop = callbacks.EarlyStopping(
    monitor="val_pr_auc",
    mode="max",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_pr_auc",
    mode="max",
    factor=0.5,
    patience=2,
    min_lr=0.00001,
    verbose=1
)

# ==========================================
# 9. START TRAINING
# ==========================================

print("\nStarting NeuroAI CNN training...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[
        checkpoint,
        early_stop,
        reduce_lr
    ],
    verbose=1
)

# ==========================================
# 10. SAVE TRAINING RESULTS
# ==========================================

model.save(MODEL_DIR + "neuroai_last.keras")

with open(MODEL_DIR + "training_history.csv", "w", newline="") as f:

    writer = csv.writer(f)

    keys = list(history.history.keys())

    writer.writerow(["epoch"] + keys)

    for i in range(len(history.history["loss"])):

        writer.writerow(
            [i + 1] + [history.history[k][i] for k in keys]
        )

print("\n" + "=" * 50)
print("NEUROAI TRAINING FINISHED")
print("=" * 50)

print("Best model:", best_model_path)
print("Last model:", MODEL_DIR + "neuroai_last.keras")
print("Normalization: models/neuroai_normalization.npz")
print("Training history: models/training_history.csv")

print("\nTesting data has NOT been used for training.")
print("Next step: Final evaluation on unseen patients.")
