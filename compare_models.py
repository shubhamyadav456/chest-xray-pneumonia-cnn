"""
compare_models.py
------------------
Compares test-set performance of two trained models (e.g. ResNet18 vs
EfficientNet-B0) side by side.

Prerequisite: train both models first, e.g.
    python train.py --architecture resnet18
    python train.py --architecture efficientnet_b0

Run:
    python compare_models.py
"""

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from data_prep import get_dataloaders
from model import get_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS_TO_COMPARE = [
    ("resnet18", "best_model_resnet18.pth"),
    ("efficientnet_b0", "best_model_efficientnet_b0.pth"),
]


def evaluate_model(architecture, weights_path, test_loader, classes):
    model = get_model(num_classes=len(classes), architecture=architecture).to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted"
    )
    auc = roc_auc_score(all_labels, all_probs)

    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1, "auc": auc}


def main():
    _, _, test_loader, classes = get_dataloaders()

    results = {}
    for architecture, weights_path in MODELS_TO_COMPARE:
        try:
            results[architecture] = evaluate_model(architecture, weights_path, test_loader, classes)
        except FileNotFoundError:
            print(f"Skipping {architecture}: '{weights_path}' not found. Train it first.")

    if not results:
        print("No trained models found to compare. Train models first with train.py.")
        return

    print(f"\n{'Metric':<12}" + "".join(f"{name:>18}" for name in results))
    for metric in ["accuracy", "precision", "recall", "f1", "auc"]:
        row = f"{metric:<12}"
        for name in results:
            row += f"{results[name][metric]:>18.4f}"
        print(row)


if __name__ == "__main__":
    main()