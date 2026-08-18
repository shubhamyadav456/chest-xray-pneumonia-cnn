"""
data_prep.py
------------
Loads the Chest X-Ray (Pneumonia) dataset and builds PyTorch DataLoaders
with preprocessing + augmentation.

Dataset (download once, manually or via Kaggle API):
    Kaggle: "Chest X-Ray Images (Pneumonia)" by Paul Mooney
    https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Expected folder structure after download & extraction:

    data/
      chest_xray/
        train/
          NORMAL/
          PNEUMONIA/
        val/
          NORMAL/
          PNEUMONIA/
        test/
          NORMAL/
          PNEUMONIA/

How to download (run once in terminal, needs a free Kaggle account + API key):
    pip install kaggle
    # place kaggle.json (from your Kaggle account settings) in ~/.kaggle/
    kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data/
    unzip data/chest-xray-pneumonia.zip -d data/
"""

import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

DATA_DIR = "data/chest-xray-pneumonia/chest_xray"
IMG_SIZE = 224
BATCH_SIZE = 16  # kept small for 4GB VRAM GPUs; increase if you have more VRAM


def get_dataloaders(data_dir=DATA_DIR, batch_size=BATCH_SIZE):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: '{data_dir}'.\n"
            f"Make sure you've downloaded and extracted the dataset "
            f"(see README.md for instructions) before running this script."
        )
    for split in ("train", "val", "test"):
        split_path = os.path.join(data_dir, split)
        if not os.path.isdir(split_path):
            raise FileNotFoundError(
                f"Expected subfolder '{split}' not found inside '{data_dir}'. "
                f"Check that the dataset was extracted correctly."
            )

    # Training transforms: includes augmentation to reduce overfitting
    # (the dataset is imbalanced and not huge, so augmentation matters)
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        # ImageNet mean/std, since we use an ImageNet-pretrained backbone
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ])

    # Val/test transforms: NO augmentation, just resize + normalize
    eval_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(f"{data_dir}/train", transform=train_transform)
    val_dataset = datasets.ImageFolder(f"{data_dir}/val", transform=eval_transform)
    test_dataset = datasets.ImageFolder(f"{data_dir}/test", transform=eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    print(f"Classes: {train_dataset.classes}")  # ['NORMAL', 'PNEUMONIA']
    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}, Test size: {len(test_dataset)}")

    return train_loader, val_loader, test_loader, train_dataset.classes


def get_class_weights(data_dir=DATA_DIR):
    """
    The Kaggle pneumonia dataset is imbalanced (more PNEUMONIA than NORMAL
    images). This computes class weights so the loss function penalizes
    mistakes on the minority class (NORMAL) more heavily -> better recall.
    """
    import os
    train_dir = f"{data_dir}/train"
    counts = {}
    for cls in os.listdir(train_dir):
        cls_path = os.path.join(train_dir, cls)
        if os.path.isdir(cls_path):
            counts[cls] = len(os.listdir(cls_path))

    total = sum(counts.values())
    classes = sorted(counts.keys())  # alphabetical: NORMAL, PNEUMONIA
    weights = [total / (len(classes) * counts[c]) for c in classes]
    return torch.tensor(weights, dtype=torch.float)


if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_dataloaders()
    weights = get_class_weights()
    print("Class weights (for imbalance):", weights)