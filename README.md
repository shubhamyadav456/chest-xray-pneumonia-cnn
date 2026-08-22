# Chest X-Ray Pneumonia Classification (CNN + Transfer Learning + Grad-CAM)

![CI](https://github.com/shubhamyadav456/chest-xray-pneumonia-cnn/actions/workflows/ci.yml/badge.svg)

A complete image analysis pipeline: dataset -> preprocessing -> CNN model ->
training -> evaluation -> interpretability (Grad-CAM).

## Setup

```bash
cd chest-xray-cnn
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

Dataset: **Chest X-Ray Images (Pneumonia)** — Kaggle, by Paul Mooney
(~5,800 images, 2 classes: NORMAL / PNEUMONIA)

Option A — Kaggle CLI:
```bash
pip install kaggle
# put your kaggle.json (from kaggle.com -> Account -> Create New API Token)
# into ~/.kaggle/kaggle.json
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data/
cd data && unzip chest-xray-pneumonia.zip && cd ..
```

Option B — download manually from the Kaggle page and unzip into `data/`
so you end up with:
```
data/chest_xray/train/NORMAL, data/chest_xray/train/PNEUMONIA
data/chest_xray/val/...
data/chest_xray/test/...
```

## Train

```bash
python train.py
```
This saves `best_model_resnet18.pth` and `training_curves.png`.

Optional flags to customize training:
```bash
python train.py --epochs 15 --lr 0.0001 --batch-size 16 --architecture efficientnet_b0
```
Supported architectures: `resnet18` (default) and `efficientnet_b0`.

## Evaluate

```bash
python evaluate.py
```
This produces `confusion_matrix.png` and `roc_curve.png` + prints
precision/recall/F1 in the terminal.

## Compare architectures

After training both `resnet18` and `efficientnet_b0`, compare their
test-set performance side by side:
```bash
python train.py --architecture resnet18
python train.py --architecture efficientnet_b0
python compare_models.py
```

## Interpretability — Grad-CAM

```bash
python gradcam.py --image data/chest_xray/test/PNEUMONIA/some_image.jpeg
```
This produces `gradcam_output.png` — a heatmap overlay showing where the
model is "looking" when it makes a prediction.

## Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Pipeline Summary

| Stage | What happens | File |
|---|---|---|
| Data | Load X-ray images, resize to 224x224, normalize, augment (flip/rotate/jitter), handle class imbalance | `data_prep.py` |
| Model | ResNet18 CNN, pretrained on ImageNet, final layer replaced for 2-class output | `model.py` |
| Training | Fine-tune with Adam optimizer, weighted cross-entropy loss, LR scheduler | `train.py` |
| Evaluation | Accuracy, precision, recall, F1, confusion matrix, ROC-AUC | `evaluate.py` |
| Insight | Grad-CAM heatmaps showing model attention on lung regions | `gradcam.py` |

---

## Results

| Metric | Value |
|---|---|
| Test Accuracy | 89% |
| Pneumonia Recall | 99% |
| Normal Recall | 74% |
| ROC-AUC | 0.968 |

The model achieves high recall on Pneumonia cases, which is important in a
medical screening context — missing an actual case is costlier than a false
alarm. Grad-CAM visualizations confirm the model focuses on lung regions
when making predictions.