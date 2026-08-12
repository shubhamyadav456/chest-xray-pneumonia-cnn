"""
tests/test_data_prep.py
------------------------
Basic sanity tests for the data preprocessing utilities.

Note: These tests check the class-weight computation logic using a
temporary fake folder structure, so they don't require the full
5,800-image dataset to be downloaded to run.

Run:
    pytest tests/test_data_prep.py -v
"""

import os
import sys
import tempfile
import shutil

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_prep import get_class_weights


def _make_fake_dataset(base_dir, normal_count, pneumonia_count):
    """Creates a fake train/ folder with empty files to test class-weight logic."""
    train_dir = os.path.join(base_dir, "train")
    normal_dir = os.path.join(train_dir, "NORMAL")
    pneumonia_dir = os.path.join(train_dir, "PNEUMONIA")
    os.makedirs(normal_dir)
    os.makedirs(pneumonia_dir)

    for i in range(normal_count):
        open(os.path.join(normal_dir, f"img_{i}.jpeg"), "w").close()
    for i in range(pneumonia_count):
        open(os.path.join(pneumonia_dir, f"img_{i}.jpeg"), "w").close()


def test_class_weights_favor_minority_class():
    """The minority class (fewer images) should get a HIGHER weight."""
    tmp_dir = tempfile.mkdtemp()
    try:
        # NORMAL is the minority class here (100 vs 300), like the real dataset
        _make_fake_dataset(tmp_dir, normal_count=100, pneumonia_count=300)

        weights = get_class_weights(data_dir=tmp_dir)

        # classes are sorted alphabetically: NORMAL, PNEUMONIA
        normal_weight, pneumonia_weight = weights[0].item(), weights[1].item()

        assert normal_weight > pneumonia_weight, (
            "Minority class (NORMAL) should have a higher weight than "
            "the majority class (PNEUMONIA)"
        )
    finally:
        shutil.rmtree(tmp_dir)


def test_class_weights_equal_when_balanced():
    """If both classes have equal counts, weights should be roughly equal."""
    tmp_dir = tempfile.mkdtemp()
    try:
        _make_fake_dataset(tmp_dir, normal_count=50, pneumonia_count=50)

        weights = get_class_weights(data_dir=tmp_dir)

        assert abs(weights[0].item() - weights[1].item()) < 1e-6, (
            "Weights should be equal for a balanced dataset"
        )
    finally:
        shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    test_class_weights_favor_minority_class()
    test_class_weights_equal_when_balanced()
    print("All data_prep tests passed!")