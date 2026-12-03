
import os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patches as mpatches

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications.resnet50 import preprocess_input
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

print("=" * 65)
print("   PNEUMONIA DETECTION SYSTEM — LIVE DEMO")
print("=" * 65)
print(f"TensorFlow: {tf.__version__}\n")

IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
MODEL_PATH = "pneumonia_best_improved.keras"
base_dir   = os.path.join("chest_xray", "chest_xray")
test_dir   = os.path.join(base_dir, "test")

# ── Load model ────────────────────────────────────────────────
print(f"Loading model: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded!\n")

# ── Load test dataset ─────────────────────────────────────────
test_ds_raw = image_dataset_from_directory(
    test_dir, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode='binary', shuffle=False)
class_names = test_ds_raw.class_names
print(f"Classes: {class_names}")
print(f"Test samples: {test_ds_raw.cardinality().numpy() * BATCH_SIZE} (approx)\n")

AUTOTUNE = tf.data.AUTOTUNE
test_ds = test_ds_raw.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

# ── Evaluate ──────────────────────────────────────────────────
print("--- Test Set Evaluation ---")
results = model.evaluate(test_ds, verbose=1)
test_loss, test_acc, test_auc_m, test_prec, test_rec = results

y_pred_probs = model.predict(test_ds, verbose=1).flatten()
y_pred = (y_pred_probs > 0.5).astype(int)
y_true = np.concatenate([y.numpy() for _, y in test_ds]).flatten()

cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()
sensitivity  = tp / (tp + fn) * 100
specificity  = tn / (tn + fp) * 100
f1           = 2 * test_prec * test_rec / (test_prec + test_rec + 1e-8)
fpr, tpr, _  = roc_curve(y_true, y_pred_probs)
roc_auc_val  = auc(fpr, tpr)

print(classification_report(y_true, y_pred, target_names=class_names))
print(f"{'='*65}")
print(f"  Accuracy    : {test_acc*100:.2f}%")
print(f"  AUC         : {roc_auc_val:.4f}")
print(f"  F1 Score    : {f1*100:.2f}%")
print(f"  Sensitivity : {sensitivity:.2f}%  (pneumonia recall)")
print(f"  Specificity : {specificity:.2f}%  (normal recall)")
print(f"  Missed cases: {fn} out of {tp+fn} pneumonia")
print(f"{'='*65}\n")

# ── Sample X-ray predictions ──────────────────────────────────
print("Collecting sample images for visualization...")
sample_images, sample_labels = [], []
raw_images,    raw_labels    = [], []

# Grab raw (un-preprocessed) images for display
for imgs_raw, lbls in test_ds_raw.take(10):
    raw_images.append(imgs_raw.numpy())
    raw_labels.append(lbls.numpy())

raw_images = np.concatenate(raw_images)[:24]
raw_labels = np.concatenate(raw_labels)[:24].flatten().astype(int)

# Preprocess those same images for prediction
preprocessed = preprocess_input(raw_images.astype(np.float32))
preds_probs   = model.predict(preprocessed, verbose=0).flatten()
preds_cls     = (preds_probs > 0.5).astype(int)

# ── Figure 1: 24 Sample Predictions ──────────────────────────
fig, axes = plt.subplots(4, 6, figsize=(20, 14))
fig.suptitle("Pneumonia Detection — Sample X-Ray Predictions", fontsize=16, fontweight='bold', y=1.01)

for i, ax in enumerate(axes.flat):
    img = raw_images[i].astype(np.uint8)
    true_lbl  = class_names[raw_labels[i]]
    pred_lbl  = class_names[preds_cls[i]]
    confidence = preds_probs[i] if preds_cls[i] == 1 else 1 - preds_probs[i]
    correct    = (raw_labels[i] == preds_cls[i])

    ax.imshow(img, cmap='gray' if img.shape[-1] == 1 else None)
    ax.axis('off')

    border_color = '#2ecc71' if correct else '#e74c3c'
    for spine in ax.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(3)
        spine.set_visible(True)

    status = "✓" if correct else "✗"
    title_color = '#27ae60' if correct else '#c0392b'
    ax.set_title(
        f"{status} True: {true_lbl}\n"
        f"  Pred: {pred_lbl} ({confidence*100:.1f}%)",
        fontsize=7.5, color=title_color, fontweight='bold', pad=3)

correct_patch = mpatches.Patch(color='#2ecc71', label='Correct prediction')
wrong_patch   = mpatches.Patch(color='#e74c3c', label='Incorrect prediction')
fig.legend(handles=[correct_patch, wrong_patch], loc='lower center',
           ncol=2, fontsize=11, bbox_to_anchor=(0.5, -0.01))

plt.tight_layout()
plt.savefig("sample_predictions.png", dpi=150, bbox_inches='tight')
print("Saved: sample_predictions.png")

# ── Figure 2: Dashboard ───────────────────────────────────────
fig2, axes2 = plt.subplots(1, 3, figsize=(18, 6))
fig2.suptitle("Pneumonia Detection — Evaluation Dashboard", fontsize=15, fontweight='bold')

# Confusion Matrix
ax = axes2[0]
im = ax.imshow(cm, cmap='Blues', vmin=0)
plt.colorbar(im, ax=ax)
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(class_names, fontsize=11)
ax.set_yticklabels(class_names, fontsize=11)
ax.set_xlabel('Predicted', fontsize=12); ax.set_ylabel('True', fontsize=12)
ax.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i,j]}",
                ha='center', va='center', fontsize=22, fontweight='bold',
                color='white' if cm[i,j] > cm.max()/2 else 'black')

# ROC Curve
ax = axes2[1]
ax.plot(fpr, tpr, color='steelblue', lw=2.5, label=f'AUC = {roc_auc_val:.4f}')
ax.plot([0,1],[0,1],'gray', linestyle='--', lw=1.5)
ax.fill_between(fpr, tpr, alpha=0.15, color='steelblue')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curve', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=11); ax.grid(True, alpha=0.3)

# Metrics Bar Chart
ax = axes2[2]
metrics = ['Accuracy', 'AUC', 'Sensitivity', 'Specificity', 'F1 Score', 'Precision']
values  = [test_acc*100, roc_auc_val*100, sensitivity, specificity, f1*100, test_prec*100]
colors  = ['#3498db','#9b59b6','#2ecc71','#e67e22','#e74c3c','#1abc9c']
bars = ax.barh(metrics, values, color=colors, edgecolor='white', height=0.6)
ax.set_xlim(0, 110)
ax.set_xlabel('Score (%)', fontsize=12)
ax.set_title('Model Metrics', fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
for bar, val in zip(bars, values):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
            f'{val:.1f}%', va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig("evaluation_dashboard.png", dpi=150, bbox_inches='tight')
print("Saved: evaluation_dashboard.png")

print("\nALL DONE! Check the PNG files in your project folder.")