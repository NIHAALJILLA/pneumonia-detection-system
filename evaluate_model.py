import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Save plots to file instead of showing GUI
import matplotlib.pyplot as plt

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications.resnet50 import preprocess_input
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

print("=" * 60)
print("  PNEUMONIA DETECTION - MODEL EVALUATION")
print("=" * 60)
print(f"TensorFlow version: {tf.__version__}")

# --- Config ---
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
MODEL_PATH = "pneumonia_detection_best.keras"
base_data_dir = os.path.join("chest_xray", "chest_xray")
test_dir = os.path.join(base_data_dir, "test")

# --- Load Test Data ---
print(f"\nLoading test data from: {test_dir}")
test_ds = image_dataset_from_directory(
    test_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary',
    shuffle=False
)
class_names = test_ds.class_names
print(f"Classes: {class_names}")
print(f"Test batches: {len(test_ds)}")

# Preprocess
AUTOTUNE = tf.data.AUTOTUNE
test_ds = test_ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

# --- Load Model ---
print(f"\nLoading pre-trained model: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")
model.summary()

# --- Evaluate ---
print("\n--- Evaluating on Test Set ---")
loss, accuracy = model.evaluate(test_ds, verbose=1)
print(f"\nTest Loss:     {loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# --- Predictions ---
print("\n--- Generating Predictions ---")
y_pred_probs = model.predict(test_ds, verbose=1)
y_pred = (y_pred_probs > 0.5).astype("int32").flatten()
y_true = np.concatenate([y for x, y in test_ds], axis=0).flatten()

# --- Classification Report ---
print("\n--- Classification Report ---")
print(classification_report(y_true, y_pred, target_names=class_names))

# --- Confusion Matrix ---
conf_matrix = confusion_matrix(y_true, y_pred)
print("Confusion Matrix:")
print(conf_matrix)
tn, fp, fn, tp = conf_matrix.ravel()
sensitivity = tp / (tp + fn) * 100
specificity = tn / (tn + fp) * 100
print(f"\nSensitivity (Recall for PNEUMONIA): {sensitivity:.2f}%")
print(f"Specificity (Recall for NORMAL):    {specificity:.2f}%")

# --- Plot Confusion Matrix ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

im = axes[0].imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
axes[0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.colorbar(im, ax=axes[0])
tick_marks = np.arange(len(class_names))
axes[0].set_xticks(tick_marks)
axes[0].set_xticklabels(class_names)
axes[0].set_yticks(tick_marks)
axes[0].set_yticklabels(class_names)
axes[0].set_ylabel('True Label')
axes[0].set_xlabel('Predicted Label')
for i in range(conf_matrix.shape[0]):
    for j in range(conf_matrix.shape[1]):
        axes[0].text(j, i, str(conf_matrix[i, j]),
                     ha="center", va="center",
                     color="white" if conf_matrix[i, j] > conf_matrix.max() / 2 else "black",
                     fontsize=16, fontweight='bold')

# --- ROC Curve ---
fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
roc_auc = auc(fpr, tpr)
axes[1].plot(fpr, tpr, color='steelblue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
axes[1].plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5)
axes[1].fill_between(fpr, tpr, alpha=0.1, color='steelblue')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curve', fontsize=14, fontweight='bold')
axes[1].legend(loc='lower right')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = "evaluation_results.png"
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
print(f"\nPlot saved to: {plot_path}")

print("\n" + "=" * 60)
print("  EVALUATION COMPLETE!")
print(f"  Accuracy:    {accuracy * 100:.2f}%")
print(f"  AUC:         {roc_auc:.4f}")
print(f"  Sensitivity: {sensitivity:.2f}%")
print(f"  Specificity: {specificity:.2f}%")
print("=" * 60)