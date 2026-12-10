"""Run from rsuper_train: python -m pytest tests/test_ball_loss.py"""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from training.losses_foundation import isolate_tumor


def ellipsoid_output(size, diameters):
    # tumor probabilities that decrease smoothly from the center of an ellipsoid
    axis = torch.arange(size) - size // 2
    z, y, x = torch.meshgrid(axis, axis, axis, indexing="ij")
    a, b, c = [d / 2 for d in diameters]
    distance = ((z / a) ** 2 + (y / b) ** 2 + (x / c) ** 2).sqrt()
    return torch.sigmoid(4 * (1.2 - distance))


@pytest.mark.parametrize("diameters", [
    (11, 10, 10.5),  # example in documents/ball_loss.png: 604 voxels
    (13, 13, 13),
    (16, 10, 13),
    (20, 8, 8),
])
def test_pseudo_mask_has_the_reported_volume(diameters):
    volume = math.pi / 6 * math.prod(diameters)
    mask, small, big = isolate_tumor(
        ellipsoid_output(40, diameters), diameter=max(diameters), gaussian=True, gaussian_std=1.5,
        tumor_volume=volume, diameter_margin=0.2, volume_margin=0.2,
    )
    assert mask.sum().item() == pytest.approx(volume, rel=0.02)
    assert small.sum().item() == pytest.approx(0.8 * volume, rel=0.02)
    assert big.sum().item() == pytest.approx(1.2 * volume, rel=0.02)
