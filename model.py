"""
model.py
--------
CNN model for Pneumonia vs Normal chest X-ray classification.

We use TRANSFER LEARNING with ResNet18 (a CNN architecture pretrained on
ImageNet). This is a very standard, easy-to-explain approach:

    - ResNet18 already knows how to detect edges, textures, shapes
      (learned from millions of natural images).
    - We REPLACE its final fully-connected layer with a new one that
      outputs 2 classes (Normal / Pneumonia).
    - We fine-tune the network on our (much smaller) X-ray dataset.

Why this is a good interview answer:
    "I used a CNN (ResNet18) with transfer learning instead of training
    a CNN from scratch, because the dataset was relatively small and
    training from scratch would overfit / take much longer to converge.
    Transfer learning lets the model reuse low-level visual features
    learned from ImageNet."
"""

import torch
import torch.nn as nn
from torchvision import models


def get_model(num_classes=2, freeze_backbone=False):
    """
    Returns a ResNet18 CNN adapted for our classification task.

    Args:
        num_classes: number of output classes (2 -> Normal, Pneumonia)
        freeze_backbone: if True, freezes all conv layers and only trains
                          the final classifier layer (faster, less accurate).
                          If False, fine-tunes the whole network (slower,
                          usually better accuracy).
    """
    # Load a ResNet18 CNN pretrained on ImageNet
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace the final fully connected layer.
    # ResNet18's last layer originally outputs 1000 classes (ImageNet).
    # We swap it for a layer that outputs `num_classes` (2 in our case).
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


if __name__ == "__main__":
    # Quick sanity check
    m = get_model()
    dummy_input = torch.randn(1, 3, 224, 224)  # batch of 1 RGB 224x224 image
    output = m(dummy_input)
    print("Output shape:", output.shape)  # should be [1, 2]
    print("Total parameters:", sum(p.numel() for p in m.parameters()))
