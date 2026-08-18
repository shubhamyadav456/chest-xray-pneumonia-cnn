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

Design rationale:
    Training a CNN from scratch on ~5,800 images would likely overfit and
    take much longer to converge. Transfer learning lets the model reuse
    low-level visual features (edges, textures, shapes) already learned
    from ImageNet, so fine-tuning on the smaller X-ray dataset converges
    faster and generalizes better.
"""

import torch
import torch.nn as nn
from torchvision import models


def get_model(num_classes=2, freeze_backbone=False, architecture="resnet18"):
    """
    Returns a CNN adapted for our classification task.

    Args:
        num_classes: number of output classes (2 -> Normal, Pneumonia)
        freeze_backbone: if True, freezes all conv layers and only trains
                          the final classifier layer (faster, less accurate).
                          If False, fine-tunes the whole network (slower,
                          usually better accuracy).
        architecture: "resnet18" or "efficientnet_b0". Both are CNNs
                      pretrained on ImageNet; EfficientNet-B0 is more
                      parameter-efficient and often reaches slightly
                      better accuracy per FLOP, at the cost of being a
                      bit slower to train on small GPUs.
    """
    if architecture == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif architecture == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(f"Unknown architecture: {architecture}. Use 'resnet18' or 'efficientnet_b0'.")

    return model


if __name__ == "__main__":
    # Quick sanity check
    m = get_model()
    dummy_input = torch.randn(1, 3, 224, 224)  # batch of 1 RGB 224x224 image
    output = m(dummy_input)
    print("Output shape:", output.shape)  # should be [1, 2]
    print("Total parameters:", sum(p.numel() for p in m.parameters()))