# Pneumonia Detection System

A deep-learning project that classifies chest X-ray images into **NORMAL** and **PNEUMONIA** using transfer learning with **ResNet50**. The repository contains a Gradio prediction interface, a two-phase training script, model evaluation utilities, and saved visual summaries of the reported test-set results.

**Author:** Nihaal Jilla  
**GitHub:** [@NIHAALJILLA](https://github.com/NIHAALJILLA)

> **Medical disclaimer:** This is an educational/research project, not a medical device. Predictions may be wrong. Do not use this model for diagnosis, treatment, triage, or other clinical decisions. Always consult a qualified healthcare professional.

## Results shown in the supplied evaluation report

The uploaded dashboard and README report the following test-set results:

| Metric | Reported result |
|---|---:|
| Accuracy | 84.8% |
| ROC AUC | 0.9373 |
| Precision | 81.7% |
| F1 score | 88.9% |
| Sensitivity / pneumonia recall | 97.4% |
| Specificity / normal recall | 63.7% |

The reported confusion matrix is:

| Actual / Predicted | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 149 | 85 |
| PNEUMONIA | 10 | 380 |

These values correspond to 624 test images in the supplied report. They are reproduced here as reported project results, not as an independently rerun evaluation in this repository session.

## Generated visualizations

The supplied demo/evaluation scripts generate these files after running with the required trained model and chest X-ray test dataset:

- `sample_predictions.png` — grid of sample X-rays with true and predicted labels.
- `evaluation_dashboard.png` — confusion matrix, ROC curve, and model metric chart.
- `improved_results.png` — training/validation accuracy and loss curves, confusion matrix, and ROC curve.

The three WebP preview images supplied in the chat are not committed in this repository yet; GitHub's connected file-writing route used here accepts text files only. The scripts can regenerate the corresponding PNG plots when the model and dataset are available.

## Project structure

```text
pneumonia-detection-system/
├── app.py                 # Gradio interface for uploading and predicting an X-ray
├── train_improved.py      # ResNet50 two-phase training and evaluation script
├── evaluate_model.py      # Test-set evaluation for the original model filename
├── run_demo.py            # Evaluation dashboard and sample prediction visualizations
├── requirements.txt       # Python dependencies
├── README.md
├── .gitignore
├── assets/
│   ├── evaluation_dashboard.webp
│   ├── improved_results.webp
│   └── sample_predictions.webp
├── chest_xray/            # Dataset folder; obtain separately, not committed
└── *.keras                # Trained model files; supply or generate separately
```

## Model architecture

The improved training script builds a binary image classifier using:

1. **Input:** RGB chest X-ray resized to 224 × 224.
2. **Backbone:** ResNet50 pre-trained on ImageNet, with `include_top=False`.
3. **GlobalAveragePooling2D** to reduce the spatial feature maps.
4. **BatchNormalization**.
5. **Dense(256, ReLU)** followed by **Dropout(0.5)**.
6. **Dense(64, ReLU)** followed by **Dropout(0.3)**.
7. **Dense(1, sigmoid)** for the pneumonia probability.

The scripts use ResNet50's `preprocess_input` function for image preprocessing.

## Training strategy

`train_improved.py` uses a two-phase transfer-learning workflow:

- **Phase 1 — train the classification head:** the ResNet50 backbone is frozen; the custom dense head is trained.
- **Phase 2 — fine-tune:** the backbone is unfrozen and its bottom 70% of layers remain frozen, allowing the top portion to adapt to the chest X-ray task.

Additional training techniques include class weights, image augmentation (horizontal flip, rotation, zoom, contrast, brightness), early stopping, model checkpointing, and ReduceLROnPlateau learning-rate scheduling.

The best checkpoint is saved as `pneumonia_best_improved.keras`.

## Requirements

- Python 3.10 or 3.11 is recommended for a compatible TensorFlow environment.
- The packages listed in `requirements.txt`.
- The chest X-ray dataset in the expected directory layout.
- A trained Keras model for inference/evaluation, or the dataset to train one.

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
```

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Required model and dataset files

The two trained Keras models have been supplied for this project, but they are not yet committed to this repository. They need Git LFS because the improved model is larger than GitHub's regular 100 MB file limit. The chest X-ray dataset is still a separate prerequisite for training and full evaluation.

### Model file

The Gradio app first looks for:

```text
pneumonia_best_improved.keras
```

If it is absent, `app.py` falls back to:

```text
pneumonia_detection_best.keras
```

Upload the improved model file to the project root (or change `MODEL_PATH` accordingly) to run predictions. `run_demo.py` expects `pneumonia_best_improved.keras`; `evaluate_model.py` currently expects `pneumonia_detection_best.keras`.

The supplied model files are approximately 95.0 MB (`pneumonia_detection_best.keras`) and 239.3 MB (`pneumonia_best_improved.keras`). GitHub's regular Git file upload limit is 100 MB, so use Git LFS for both model files. Once the files are placed in the repository root, run:

```bash
git lfs install
git lfs track "*.keras"
git add .gitattributes
git add pneumonia_detection_best.keras pneumonia_best_improved.keras
git commit -m "Add trained Keras models via Git LFS"
git push origin main
```

Git LFS stores the model binaries separately from normal Git objects. Check your GitHub LFS storage and bandwidth allowance before pushing. The files are not uploaded yet; the commands above complete that upload from your computer.

### Dataset directory layout

The training/evaluation scripts expect:

```text
chest_xray/
└── chest_xray/
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── test/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── val/              # Optional separate validation folder;
                          # train_improved.py makes a 20% split from train/
```

The training script creates a 20% validation split from `train/`; its separate `test/` directory is used for final evaluation. The dataset is not included here. Obtain it from the source cited in the original project documentation and follow its terms.

## Usage

### 1. Run the Gradio web app

After installing dependencies and placing a compatible model in the project root:

```bash
python app.py
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). Upload a chest X-ray and select **Analyze X-Ray**. The interface displays class probabilities and a report.

The app also looks for optional sample images under `chest_xray/chest_xray/test/NORMAL` and `chest_xray/chest_xray/test/PNEUMONIA`.

### 2. Train the improved model

After placing the dataset in the directory layout above:

```bash
python train_improved.py
```

This trains the ResNet50 classifier, evaluates the best checkpoint, and saves `pneumonia_best_improved.keras` and `improved_results.png`.

### 3. Run the evaluation demo

Requires `pneumonia_best_improved.keras` and the test dataset:

```bash
python run_demo.py
```

It evaluates the model, prints the classification report and metrics, and generates `sample_predictions.png` and `evaluation_dashboard.png`.

### 4. Evaluate the original model

`evaluate_model.py` currently loads `pneumonia_detection_best.keras` and evaluates it on the test dataset:

```bash
python evaluate_model.py
```

## Metrics explained

- **Accuracy:** fraction of all test predictions that are correct.
- **Precision:** among images predicted as pneumonia, the fraction that truly belong to the pneumonia class.
- **Sensitivity / Recall:** among actual pneumonia images, the fraction detected by the model.
- **Specificity:** among actual normal images, the fraction correctly identified as normal.
- **F1 score:** harmonic mean of precision and recall.
- **ROC AUC:** threshold-independent measure of how well the model ranks positive examples above negative examples.

The high reported sensitivity is accompanied by lower specificity: the confusion matrix shows 85 normal images classified as pneumonia. The classification threshold in the supplied scripts is 0.5. A threshold should be selected and validated with the intended use case; these results alone do not establish clinical suitability.

## Notebook note

The supplied `ML_MINI_PROJECT_NIHAALJILLA.ipynb` is an earlier coursework notebook containing traditional ML experiments (including Logistic Regression, SVM, Random Forest, and Decision Tree examples). It is supplementary historical material and is not the same implementation as the current ResNet50 pipeline in `train_improved.py`.

## Important limitations

- A high test-set score on one dataset does not guarantee performance on other hospitals, scanners, patient groups, or image acquisition settings.
- The class distribution is imbalanced; accuracy alone is not sufficient to describe performance.
- Specificity is materially lower than sensitivity in the reported confusion matrix.
- The result images and metric values are supplied project artifacts; retrain and re-evaluate to reproduce them in a new environment.
- External validation, data governance, bias assessment, calibration, and clinical review would be required before any real-world medical use.

## License and data

No license file was included with the uploaded materials. Add a license only after deciding how the project code may be reused. Dataset and image redistribution must follow their original terms.
