
import os
import csv
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.utils import Sequence

# 1. SETTINGS
DATA_DIR = "data/processed/expanded_dataset_v3/"
MODEL_DIR = "models/"
RESULT_DIR = "results/"

BATCH_SIZE = 32
EPOCHS = 20
SEED = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)

# 2. LOAD DATA
print("Loading NeuroAI V3 dataset...")

X = np.load(DATA_DIR + "X.npy", mmap_mode="r")
y = np.load(DATA_DIR + "y.npy")
patients = np.load(DATA_DIR + "patients.npy")

split = np.load(DATA_DIR + "patient_split_indices.npz")
train_idx = split["train_idx"]
val_idx = split["val_idx"]
test_idx = split["test_idx"]

assert X.shape == (33277, 22, 2560), X.shape
assert len(y) == len(X)
assert len(patients) == len(X)

assert len(np.intersect1d(train_idx, val_idx)) == 0
assert len(np.intersect1d(train_idx, test_idx)) == 0
assert len(np.intersect1d(val_idx, test_idx)) == 0

print("Dataset:", X.shape)
print("Training windows:", len(train_idx))
print("Validation windows:", len(val_idx))
print("Test windows:", len(test_idx))

# 3. TRAINING-ONLY NORMALIZATION
print("\nCalculating normalization...")

channel_sum = np.zeros(22, dtype=np.float64)
channel_square_sum = np.zeros(22, dtype=np.float64)
total_values = 0

for start in range(0, len(train_idx), BATCH_SIZE):
    ids = train_idx[start:start + BATCH_SIZE]
    batch = np.asarray(X[ids], dtype=np.float64)

    channel_sum += batch.sum(axis=(0, 2))
    channel_square_sum += np.square(batch).sum(axis=(0, 2))
    total_values += batch.shape[0] * batch.shape[2]

    print("Normalization:", min(start + BATCH_SIZE, len(train_idx)),
          "/", len(train_idx))

mean = channel_sum / total_values
variance = channel_square_sum / total_values - mean ** 2
std = np.sqrt(np.maximum(variance, 1e-12))

np.savez(
    MODEL_DIR + "neuroai_v3_normalization.npz",
    mean=mean.astype(np.float32),
    std=std.astype(np.float32)
)

print("V3 normalization saved.")

# 4. MEMORY-EFFICIENT DATA GENERATOR
class EEGSequence(Sequence):

    def __init__(self, indices, shuffle=False):
        super().__init__()
        self.indices = np.asarray(indices)
        self.shuffle = shuffle
        self.order = np.arange(len(self.indices))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.indices) / BATCH_SIZE))

    def __getitem__(self, index):
        selected = self.order[
            index * BATCH_SIZE:(index + 1) * BATCH_SIZE
        ]
        batch_ids = self.indices[selected]

        batch = np.asarray(X[batch_ids], dtype=np.float32)

        # (batch, 22, 2560) -> (batch, 2560, 22)
        batch = np.transpose(batch, (0, 2, 1))

        batch = (
            batch - mean.astype(np.float32).reshape(1, 1, 22)
        ) / std.astype(np.float32).reshape(1, 1, 22)

        labels = y[batch_ids].astype(np.float32)

        return batch, labels

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.order)

train_data = EEGSequence(train_idx, shuffle=True)
val_data = EEGSequence(val_idx, shuffle=False)

# 5. CLASS WEIGHTS
counts = np.bincount(y[train_idx].astype(int), minlength=2)
total = counts.sum()

if counts[0] == 0 or counts[1] == 0:
    raise ValueError("Training data must contain both classes.")

class_weights = {
    0: total / (2.0 * counts[0]),
    1: total / (2.0 * counts[1])
}

print("Training class counts:", counts)
print("Class weights:", class_weights)

# 6. BUILD CNN
print("\nBuilding V3 CNN...")

model = models.Sequential([
    layers.Input(shape=(2560, 22)),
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
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="roc_auc"),
        tf.keras.metrics.AUC(name="pr_auc", curve="PR")
    ]
)

model.summary()

# 7. TRAINING CALLBACKS
best_path = MODEL_DIR + "neuroai_v3_best.keras"

checkpoint = callbacks.ModelCheckpoint(
    best_path,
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

# 8. TRAIN
print("\nStarting NeuroAI V3 training...")
print("Test data will NOT be used for training.")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, reduce_lr],
    verbose=1
)

# 9. SAVE RESULTS
model.save(MODEL_DIR + "neuroai_v3_last.keras")

with open(
    RESULT_DIR + "neuroai_v3_training_history.csv",
    "w",
    newline=""
) as f:
    writer = csv.writer(f)
    keys = list(history.history.keys())
    writer.writerow(["epoch"] + keys)

    for i in range(len(history.history["loss"])):
        writer.writerow(
            [i + 1] + [history.history[k][i] for k in keys]
        )

print("\n" + "=" * 50)
print("NEUROAI V3 TRAINING FINISHED")
print("=" * 50)
print("Best model:", best_path)
print("Last model:", MODEL_DIR + "neuroai_v3_last.keras")
print("Normalization:", MODEL_DIR + "neuroai_v3_normalization.npz")
print("Training history:", RESULT_DIR + "neuroai_v3_training_history.csv")
print("Held-out test data was NOT used for training.")
