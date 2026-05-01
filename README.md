# Surface Crack Detection

Binary image classification of concrete surface cracks using a custom CNN built with TensorFlow/Keras. Trained on 40,000 images from the [Surface Crack Detection dataset](https://www.kaggle.com/datasets/arunrk7/surface-crack-detection) and exported to multiple deployment formats.

**Test Accuracy: 99.82% | AUC: ~1.0000**

## Repository Structure

```
surface-crack-detection/
├── notebook/
│   └── crack-detection.ipynb   Main training and evaluation notebook
├── models/
│   ├── best_model.keras        Keras checkpoint (best val_accuracy)
│   ├── saved_model/            TensorFlow SavedModel
│   ├── tflite/                 TF-Lite (quantised) + label.txt
│   └── tfjs_model/             TensorFlow.js graph model
├── outputs/                    Saved figures (auto-generated)
├── data/                       Dataset — not tracked by git
│   ├── Negative/               20,000 no-crack images (227x227)
│   ├── Positive/               20,000 crack images (227x227)
│   └── splits/                 train.csv / val.csv / test.csv
├── requirements.txt
└── README.md
```

## Dataset

Source: Kaggle — [arunrk7/surface-crack-detection](https://www.kaggle.com/datasets/arunrk7/surface-crack-detection)

| Split | Images | Proportion |
|-------|--------|-----------|
| Train | 28,000 | 70% |
| Val   | 6,000  | 15% |
| Test  | 6,000  | 15% |

Classes are perfectly balanced (50/50).

## Model

4-block CNN with BatchNormalisation and GlobalAveragePooling.

```
Input (128x128x3)
Conv2D(32) -> BN -> MaxPool
Conv2D(64) -> BN -> MaxPool
Conv2D(128) -> BN -> MaxPool
Conv2D(256) -> BN -> MaxPool
GlobalAveragePooling2D
Dropout(0.5) -> Dense(128) -> Dropout(0.3) -> Dense(1, sigmoid)

Total parameters: 423,361 (1.61 MB)
```

Training used Adam (lr=1e-3), binary cross-entropy, EarlyStopping (patience=5), and ReduceLROnPlateau.

## Results

| Metric         | Value    |
|----------------|----------|
| Test Loss      | 0.0060   |
| Test Accuracy  | 99.82%   |
| Precision      | 0.9982   |
| Recall         | 0.9982   |
| F1-Score       | 0.9982   |
| ROC-AUC        | ~1.0000  |

## Setup

```bash
git clone https://github.com/akbarprdna/surface-crack-detection.git
cd surface-crack-detection
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place your `kaggle.json` in the project root, then open `notebook/crack-detection.ipynb` and run all cells. The notebook downloads the dataset automatically on first run.

## Export Formats

| Format          | Path                            | Use Case              |
|-----------------|---------------------------------|-----------------------|
| Keras           | models/best_model.keras         | Further fine-tuning   |
| TensorFlow SavedModel | models/saved_model/       | TF Serving / TFX      |
| TF-Lite         | models/tflite/model.tflite      | Mobile / edge devices |
| TensorFlow.js   | models/tfjs_model/              | Browser / Node.js     |
