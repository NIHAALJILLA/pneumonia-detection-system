
# =============================================================
#   PNEUMONIA DETECTION - IMPROVED TRAINING SCRIPT
#   Enhancements:
#     - Class weights for imbalanced dataset
#     - Fine-tuning of ResNet50 top layers
#     - Richer data augmentation
#     - ReduceLROnPlateau scheduler
#     - Full evaluation + plots saved as PNG
# =============================================================

import os, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.layers import (Input, Dense, GlobalAveragePooling2D,
                                      Dropout, BatchNormalization,
                                      RandomFlip, RandomRotation, RandomZoom,
                                      RandomContrast, RandomBrightness)
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (ModelCheckpoint, EarlyStopping,
                                         ReduceLROnPlateau)
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_curve, auc)

print("=" * 65)
print("   PNEUMONIA DETECTION - IMPROVED MODEL TRAINING")
print("=" * 65)
print(f"TensorFlow: {tf.__version__}\n")

# --- Config ---
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
EPOCHS_HEAD = 15     # Phase 1: train only the head
EPOCHS_FINE = 15     # Phase 2: fine-tune top ResNet layers
LR_HEAD     = 1e-3
LR_FINE     = 1e-5
BEST_MODEL  = "pneumonia_best_improved.keras"

base_data_dir = os.path.join("chest_xray", "chest_xray")
train_dir = os.path.join(base_data_dir, "train")
test_dir  = os.path.join(base_data_dir, "test")

# ── 1. Load datasets ─────────────────────────────────────────
print("Loading datasets...")
train_ds_raw = image_dataset_from_directory(
    train_dir, validation_split=0.2, subset="training",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='binary')

val_ds_raw = image_dataset_from_directory(
    train_dir, validation_split=0.2, subset="validation",
    seed=42, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode='binary')

test_ds_raw = image_dataset_from_directory(
    test_dir, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode='binary', shuffle=False)

class_names = train_ds_raw.class_names
print(f"Classes: {class_names}")

# ── 2. Compute class weights (handle imbalance) ───────────────
all_labels = np.concatenate([y.numpy() for _, y in train_ds_raw])
n_normal    = int(np.sum(all_labels == 0))
n_pneumonia = int(np.sum(all_labels == 1))
total       = n_normal + n_pneumonia
class_weight = {
    0: total / (2.0 * n_normal),
    1: total / (2.0 * n_pneumonia)
}
print(f"Normal: {n_normal} | Pneumonia: {n_pneumonia}")
print(f"Class weights → Normal: {class_weight[0]:.3f} | Pneumonia: {class_weight[1]:.3f}")

# ── 3. Augmentation & preprocessing pipeline ─────────────────
data_augmentation = Sequential([
    RandomFlip("horizontal"),
    RandomRotation(0.15),
    RandomZoom(0.15),
    RandomContrast(0.15),
    RandomBrightness(0.15),
], name="augmentation")

AUTOTUNE = tf.data.AUTOTUNE

def prepare(ds, shuffle=False, augment=False):
    if shuffle:
        ds = ds.shuffle(2000, seed=42)
    if augment:
        ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y),
                    num_parallel_calls=AUTOTUNE)
    ds = ds.map(lambda x, y: (preprocess_input(x), y),
                num_parallel_calls=AUTOTUNE)
    return ds.cache().prefetch(AUTOTUNE)

train_ds = prepare(train_ds_raw, shuffle=True, augment=True)
val_ds   = prepare(val_ds_raw)
test_ds  = prepare(test_ds_raw)

# ── 4. Build model ────────────────────────────────────────────
print("\nBuilding model (ResNet50 + custom head)...")
base_model = ResNet50(input_shape=IMG_SIZE + (3,),
                      include_top=False, weights='imagenet')
base_model.trainable = False   # Freeze for phase 1

inputs = Input(shape=IMG_SIZE + (3,))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
x = Dense(64, activation='relu')(x)
x = Dropout(0.3)(x)
outputs = Dense(1, activation='sigmoid')(x)

model = Model(inputs, outputs)
model.compile(optimizer=Adam(LR_HEAD),
              loss='binary_crossentropy',
              metrics=['accuracy',
                       tf.keras.metrics.AUC(name='auc'),
                       tf.keras.metrics.Precision(name='precision'),
                       tf.keras.metrics.Recall(name='recall')])
model.summary()

# ── 5. Phase 1 — Train head ───────────────────────────────────
print("\n" + "="*65)
print("  PHASE 1: Training classifier head (base frozen)")
print("="*65)

callbacks_phase1 = [
    ModelCheckpoint(BEST_MODEL, save_best_only=True,
                    monitor='val_auc', mode='max', verbose=1),
    EarlyStopping(monitor='val_auc', patience=5,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                      patience=3, min_lr=1e-7, verbose=1),
]

history1 = model.fit(
    train_ds, epochs=EPOCHS_HEAD, validation_data=val_ds,
    callbacks=callbacks_phase1, class_weight=class_weight)

# ── 6. Phase 2 — Fine-tune top ResNet layers ─────────────────
print("\n" + "="*65)
print("  PHASE 2: Fine-tuning top ResNet50 layers")
print("="*65)

# Unfreeze the top ~30% of ResNet50 layers
base_model.trainable = True
fine_tune_at = int(len(base_model.layers) * 0.7)
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

trainable = sum(1 for l in base_model.layers if l.trainable)
print(f"Trainable ResNet layers: {trainable}/{len(base_model.layers)}")

model.compile(optimizer=Adam(LR_FINE),
              loss='binary_crossentropy',
              metrics=['accuracy',
                       tf.keras.metrics.AUC(name='auc'),
                       tf.keras.metrics.Precision(name='precision'),
                       tf.keras.metrics.Recall(name='recall')])

callbacks_phase2 = [
    ModelCheckpoint(BEST_MODEL, save_best_only=True,
                    monitor='val_auc', mode='max', verbose=1),
    EarlyStopping(monitor='val_auc', patience=7,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3,
                      patience=3, min_lr=1e-8, verbose=1),
]

history2 = model.fit(
    train_ds,
    epochs=EPOCHS_HEAD + EPOCHS_FINE,
    initial_epoch=len(history1.history['loss']),
    validation_data=val_ds,
    callbacks=callbacks_phase2,
    class_weight=class_weight)

# ── 7. Evaluation ─────────────────────────────────────────────
print("\n" + "="*65)
print("  EVALUATING BEST MODEL ON TEST SET")
print("="*65)

model = tf.keras.models.load_model(BEST_MODEL)
results = model.evaluate(test_ds, verbose=1)
test_loss, test_acc, test_auc, test_prec, test_rec = results

y_pred_probs = model.predict(test_ds, verbose=1).flatten()
y_pred = (y_pred_probs > 0.5).astype(int)
y_true = np.concatenate([y.numpy() for _, y in test_ds]).flatten()

print("\n--- Classification Report ---")
print(classification_report(y_true, y_pred, target_names=class_names))

cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn) * 100
specificity = tn / (tn + fp) * 100
f1 = 2 * (test_prec * test_rec) / (test_prec + test_rec + 1e-8)

print(f"\n{'='*65}")
print(f"  FINAL RESULTS")
print(f"{'='*65}")
print(f"  Test Accuracy  : {test_acc*100:.2f}%")
print(f"  AUC            : {test_auc:.4f}")
print(f"  Precision      : {test_prec*100:.2f}%")
print(f"  Recall         : {test_rec*100:.2f}%")
print(f"  F1 Score       : {f1*100:.2f}%")
print(f"  Sensitivity    : {sensitivity:.2f}%")
print(f"  Specificity    : {specificity:.2f}%")
print(f"{'='*65}")

# ── 8. Plots ──────────────────────────────────────────────────
# Combine histories
def combine(key):
    h1 = history1.history.get(key, [])
    h2 = history2.history.get(key, [])
    return h1 + h2

acc     = combine('accuracy');     val_acc  = combine('val_accuracy')
loss    = combine('loss');         val_loss = combine('val_loss')
auc_h   = combine('auc');         val_auc  = combine('val_auc')
epochs_range = range(len(acc))
ft_start = len(history1.history['loss'])

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Pneumonia Detection - Improved Model Results', fontsize=16, fontweight='bold')

# Accuracy
ax = axes[0, 0]
ax.plot(epochs_range, acc, label='Train', color='steelblue')
ax.plot(epochs_range, val_acc, label='Validation', color='coral')
ax.axvline(ft_start, linestyle='--', color='gray', label='Fine-tune start')
ax.set_title('Accuracy'); ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy')
ax.legend(); ax.grid(True, alpha=0.3)

# Loss
ax = axes[0, 1]
ax.plot(epochs_range, loss, label='Train', color='steelblue')
ax.plot(epochs_range, val_loss, label='Validation', color='coral')
ax.axvline(ft_start, linestyle='--', color='gray', label='Fine-tune start')
ax.set_title('Loss'); ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
ax.legend(); ax.grid(True, alpha=0.3)

# Confusion Matrix
ax = axes[1, 0]
im = ax.imshow(cm, cmap='Blues')
plt.colorbar(im, ax=ax)
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(class_names); ax.set_yticklabels(class_names)
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
ax.set_title('Confusion Matrix')
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                color='white' if cm[i,j] > cm.max()/2 else 'black',
                fontsize=18, fontweight='bold')

# ROC
ax = axes[1, 1]
fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
roc_auc_val = auc(fpr, tpr)
ax.plot(fpr, tpr, color='steelblue', lw=2, label=f'AUC = {roc_auc_val:.4f}')
ax.plot([0,1],[0,1], 'gray', linestyle='--', lw=1.5)
ax.fill_between(fpr, tpr, alpha=0.1, color='steelblue')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve'); ax.legend(loc='lower right'); ax.grid(True, alpha=0.3)

plt.tight_layout()
plot_path = "improved_results.png"
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
print(f"\nPlots saved to: {plot_path}")
print("DONE!")