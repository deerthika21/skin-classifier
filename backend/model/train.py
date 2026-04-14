import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import os

# ── Config ──────────────────────────────────────────────
IMG_SIZE   = 224
BATCH_SIZE = 32
EPOCHS     = 30
DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
IMG_DIR    = os.path.join(DATA_DIR, "images")

CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
CLASS_LABELS = {
    "MEL":   "Melanoma",
    "NV":    "Melanocytic nevi",
    "BCC":   "Basal cell carcinoma",
    "AKIEC": "Actinic keratoses",
    "BKL":   "Benign keratosis",
    "DF":    "Dermatofibroma",
    "VASC":  "Vascular lesions"
}

# ── Load CSV ─────────────────────────────────────────────
df = pd.read_csv(os.path.join(DATA_DIR, "GroundTruth.csv"))
df["path"] = df["image"].apply(lambda x: os.path.join(IMG_DIR, x + ".jpg"))
df = df[df["path"].apply(os.path.exists)].reset_index(drop=True)
df["label"] = df[CLASS_NAMES].values.argmax(axis=1)
print(f"Images found: {len(df)}")

# ── Class distribution plot ───────────────────────────────
class_counts = df["label"].value_counts().sort_index()
plt.figure(figsize=(10, 4))
sns.barplot(x=[CLASS_LABELS[CLASS_NAMES[i]] for i in class_counts.index],
            y=class_counts.values)
plt.title("Class Distribution")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("class_distribution.png")
plt.close()
print("Saved class_distribution.png")

# ── Oversample minority classes ───────────────────────────
max_count = df["label"].value_counts().max()
balanced = []
for cls in df["label"].unique():
    cls_df = df[df["label"] == cls]
    multiplier = min(6, max_count // len(cls_df) + 1)
    balanced.append(cls_df.sample(min(max_count, len(cls_df) * multiplier),
                                  replace=True, random_state=42))
df_balanced = pd.concat(balanced).sample(frac=1, random_state=42).reset_index(drop=True)
print("Balanced counts:", df_balanced["label"].value_counts().to_dict())

# ── Train/val/test split ──────────────────────────────────
train_df, temp_df = train_test_split(df_balanced, test_size=0.2,
                                     stratify=df_balanced["label"], random_state=42)
val_df, test_df   = train_test_split(temp_df, test_size=0.5,
                                     stratify=temp_df["label"], random_state=42)
print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

# ── Dataset pipeline ──────────────────────────────────────
def make_dataset(df_subset, augment=False):
    paths  = df_subset["path"].values
    labels = df_subset["label"].values

    def load_and_preprocess(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        # EfficientNet-specific preprocessing (scales to -1 to 1)
        img = tf.keras.applications.efficientnet.preprocess_input(img)
        if augment:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            img = tf.image.random_brightness(img, 0.1)
            img = tf.image.random_contrast(img, 0.9, 1.1)
        label = tf.one_hot(label, depth=7)
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.shuffle(1000) if augment else ds
    ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print("Building datasets...")
train_ds = make_dataset(train_df, augment=True)
val_ds   = make_dataset(val_df,   augment=False)
test_ds  = make_dataset(test_df,  augment=False)
print("Datasets ready!")

# ── Build model ───────────────────────────────────────────
base = EfficientNetB0(weights="imagenet", include_top=False,
                      input_shape=(IMG_SIZE, IMG_SIZE, 3))
base.trainable = False

inputs  = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x       = base(inputs, training=False)
x       = layers.GlobalAveragePooling2D()(x)
x       = layers.BatchNormalization()(x)
x       = layers.Dense(256, activation="relu")(x)
x       = layers.Dropout(0.4)(x)
x       = layers.Dense(128, activation="relu")(x)
x       = layers.Dropout(0.3)(x)
outputs = layers.Dense(7, activation="softmax")(x)
model   = models.Model(inputs, outputs)
model.summary()

callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy"),
    ReduceLROnPlateau(factor=0.3, patience=3, monitor="val_loss"),
    ModelCheckpoint("skin_model.keras", save_best_only=True, monitor="val_accuracy")
]

# ── Phase 1: Train head only ──────────────────────────────
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="categorical_crossentropy", metrics=["accuracy"])
print("\nPhase 1: training head...")
model.fit(train_ds, validation_data=val_ds, epochs=15, callbacks=callbacks)

# ── Phase 2: Fine-tune top layers ─────────────────────────
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="categorical_crossentropy", metrics=["accuracy"])
print("\nPhase 2: fine-tuning...")
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

# ── Evaluate ──────────────────────────────────────────────
test_loss, test_acc = model.evaluate(test_ds)
print(f"\nTest accuracy: {test_acc:.3f}")

# ── Confusion matrix ──────────────────────────────────────
from sklearn.metrics import confusion_matrix, classification_report
y_true, y_pred = [], []
for imgs, lbls in test_ds:
    preds = model.predict(imgs, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(np.argmax(lbls.numpy(), axis=1))

class_list = list(CLASS_LABELS.values())
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_list,
            yticklabels=class_list, cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()
print(classification_report(y_true, y_pred, target_names=class_list))
print("Done! Model saved as skin_model.keras")