"""
tests/test_model.py
--------------------
Basic sanity tests for the CNN model.

Run:
    pytest tests/test_model.py -v
"""

import torch
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import get_model


def test_model_output_shape():
    """Model should output a tensor of shape [batch_size, num_classes]."""
    model = get_model(num_classes=2)
    model.eval()

    dummy_input = torch.randn(4, 3, 224, 224)  # batch of 4 RGB images
    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (4, 2), f"Expected shape (4, 2), got {output.shape}"


def test_model_output_is_finite():
    """Model output should not contain NaN or Inf values."""
    model = get_model(num_classes=2)
    model.eval()

    dummy_input = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)

    assert torch.isfinite(output).all(), "Model output contains NaN or Inf values"


def test_model_num_classes_configurable():
    """Model should support a different number of output classes."""
    model = get_model(num_classes=5)
    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (1, 5)


if __name__ == "__main__":
    test_model_output_shape()
    test_model_output_is_finite()
    test_model_num_classes_configurable()
    print("All model tests passed!")