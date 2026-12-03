# =============================================================
#   PNEUMONIA DETECTION SYSTEM — Web UI (Gradio)
#   Upload a chest X-ray image and get instant prediction
# =============================================================

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
from PIL import Image

# --- Load Model ---
MODEL_PATH = "pneumonia_best_improved.keras"
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "pneumonia_detection_best.keras"

print(f"Loading model: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

IMG_SIZE = (224, 224)

def predict_pneumonia(image):
    """Predict if a chest X-ray shows pneumonia."""
    if image is None:
        return None, None

    # Preprocess image
    img = Image.fromarray(image).resize(IMG_SIZE)
    img_array = np.array(img)

    # Handle grayscale
    if len(img_array.shape) == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[-1] == 1:
        img_array = np.concatenate([img_array] * 3, axis=-1)
    elif img_array.shape[-1] == 4:  # RGBA
        img_array = img_array[:, :, :3]

    img_array = img_array.astype(np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Predict
    prediction = model.predict(img_array, verbose=0)[0][0]

    normal_conf = float(1 - prediction)
    pneumonia_conf = float(prediction)

    result = {
        "NORMAL": normal_conf,
        "PNEUMONIA": pneumonia_conf
    }

    # Detailed report
    diagnosis = "PNEUMONIA" if prediction > 0.5 else "NORMAL"
    confidence = max(normal_conf, pneumonia_conf) * 100

    report = f"""
## 🩺 Diagnosis: **{diagnosis}**
### Confidence: **{confidence:.1f}%**

---

| Class | Probability |
|-------|------------|
| ✅ Normal | {normal_conf*100:.2f}% |
| 🔴 Pneumonia | {pneumonia_conf*100:.2f}% |

---

> {"⚠️ **Pneumonia detected!** Please consult a medical professional for confirmation." if diagnosis == "PNEUMONIA" else "✅ **No pneumonia detected.** The X-ray appears normal."}

> **Disclaimer**: This is an AI-assisted tool and should NOT replace professional medical diagnosis.
"""
    return result, report


# --- Build Gradio Interface ---
import gradio as gr

# Sample images for quick demo
sample_dir = os.path.join("chest_xray", "chest_xray", "test")
examples = []
for cls in ["NORMAL", "PNEUMONIA"]:
    cls_dir = os.path.join(sample_dir, cls)
    if os.path.exists(cls_dir):
        files = os.listdir(cls_dir)[:3]
        for f in files:
            examples.append(os.path.join(cls_dir, f))

with gr.Blocks(
    title="Pneumonia Detection System",
) as demo:

    gr.HTML("""
    <div style="text-align: center; padding: 20px;">
        <h1 style="color: #1a73e8; margin-bottom: 5px;">🫁 Pneumonia Detection System</h1>
        <p style="color: #666; font-size: 16px;">
            AI-powered chest X-ray analysis using ResNet50 Transfer Learning
        </p>
        <p style="color: #999; font-size: 13px;">
            Upload a chest X-ray image to get an instant pneumonia diagnosis
        </p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                label="📤 Upload Chest X-Ray",
                type="numpy",
                height=350,
            )
            submit_btn = gr.Button(
                "🔍 Analyze X-Ray",
                variant="primary",
                size="lg"
            )

        with gr.Column(scale=1):
            label_output = gr.Label(
                label="📊 Prediction Probabilities",
                num_top_classes=2
            )
            report_output = gr.Markdown(
                label="📋 Detailed Report"
            )

    if examples:
        gr.Examples(
            examples=examples,
            inputs=image_input,
            label="📂 Sample X-Rays (click to try)"
        )

    gr.HTML("""
    <div style="text-align: center; padding: 15px; color: #999; font-size: 12px; border-top: 1px solid #eee; margin-top: 20px;">
        <p><strong>Model:</strong> ResNet50 (Fine-tuned) | <strong>Accuracy:</strong> 84.8% |
        <strong>AUC:</strong> 0.937 | <strong>Sensitivity:</strong> 97.4%</p>
        <p>⚠️ For educational and research purposes only. Not a substitute for professional medical diagnosis.</p>
    </div>
    """)

    submit_btn.click(
        fn=predict_pneumonia,
        inputs=image_input,
        outputs=[label_output, report_output]
    )

    image_input.change(
        fn=predict_pneumonia,
        inputs=image_input,
        outputs=[label_output, report_output]
    )

if __name__ == "__main__":
    print("\n🚀 Starting Pneumonia Detection Web UI...")
    print("   Open http://localhost:7860 in your browser\n")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
    )