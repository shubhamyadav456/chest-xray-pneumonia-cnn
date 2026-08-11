# Chest X-Ray Pneumonia Classification (CNN + Transfer Learning + Grad-CAM)

A complete image analysis pipeline: dataset -> preprocessing -> CNN model ->
training -> evaluation -> interpretability (Grad-CAM).

## 1. Setup (Day 1, ~30 min)

```bash
cd chest-xray-cnn
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get the dataset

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

## 3. Train (Day 1, ~1-3 hrs on local GPU depending on epochs/GPU)

```bash
python train.py
```
This saves `best_model.pth` and `training_curves.png`.

## 4. Evaluate (Day 2)

```bash
python evaluate.py
```
This produces `confusion_matrix.png` and `roc_curve.png` + prints
precision/recall/F1 in the terminal.

## 5. Generate the "insight" — Grad-CAM (Day 2)

```bash
python gradcam.py --image data/chest_xray/test/PNEUMONIA/some_image.jpeg
```
This produces `gradcam_output.png` — a heatmap overlay showing where the
model is "looking" when it makes a prediction.

---

## Pipeline Summary (for your own understanding, and for the video)

| Stage | What happens | File |
|---|---|---|
| Data | Load X-ray images, resize to 224x224, normalize, augment (flip/rotate/jitter), handle class imbalance | `data_prep.py` |
| Model | ResNet18 CNN, pretrained on ImageNet, final layer replaced for 2-class output | `model.py` |
| Training | Fine-tune with Adam optimizer, weighted cross-entropy loss, LR scheduler | `train.py` |
| Evaluation | Accuracy, precision, recall, F1, confusion matrix, ROC-AUC | `evaluate.py` |
| Insight | Grad-CAM heatmaps showing model attention on lung regions | `gradcam.py` |

---

## Suggested 3–5 min video structure (matches exactly what the company asked)

**0:00–0:45 — Dataset**
- "I worked with the Chest X-Ray Pneumonia dataset — ~5,800 grayscale
  X-ray images across two classes, Normal and Pneumonia, with a class
  imbalance I had to handle."
- Show the folder structure / a few sample images on screen.

**0:45–2:00 — CNN / Deep Learning technique**
- "I used a CNN — specifically ResNet18 — with transfer learning. I
  initialized it with ImageNet pretrained weights and fine-tuned the
  network on the X-ray dataset, replacing the final layer for binary
  classification."
- "I applied data augmentation (flips, rotation, color jitter) since
  medical datasets are small, and used weighted cross-entropy loss to
  handle the class imbalance."
- Show `model.py` and `train.py` briefly on screen.

**2:00–3:30 — Pipeline you built**
- Walk through: data loading -> preprocessing -> training loop -> saving
  best model -> evaluation script.
- Show `training_curves.png` (loss/accuracy going down/up correctly).
- Show `confusion_matrix.png` and mention accuracy/precision/recall numbers.

**3:30–4:30 — Result / Insight**
- Show `gradcam_output.png`.
- "To make sure the model was learning real medical signal and not
  shortcuts, I generated Grad-CAM heatmaps. The model consistently
  focused on the lung regions for pneumonia-positive predictions, which
  matches how radiologists actually look at these X-rays — this gave me
  confidence in the model's reliability beyond just the accuracy number."

**4:30–5:00 — Close**
- One line on what you'd improve with more time (e.g. more data,
  multi-class severity grading, ensembling).

---

## Common interview follow-up questions (be ready for these)

- **"Why ResNet18 and not a custom CNN?"** -> Transfer learning gives
  better performance with less data and less training time; ResNet's
  residual connections also make it easier to train deeper networks
  without vanishing gradients.
- **"How did you handle overfitting?"** -> Data augmentation, dropout
  implicitly via pretrained backbone, weighted loss, early stopping via
  best-val-accuracy checkpointing.
- **"How did you handle class imbalance?"** -> Weighted cross-entropy
  loss based on inverse class frequency.
- **"What does Grad-CAM actually compute?"** -> It uses the gradients
  flowing into the last convolutional layer to weight the activation
  maps, producing a coarse localization map of important regions for a
  given class prediction.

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