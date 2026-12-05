"""Shape and dtype checks for the frozen C2 preprocessing interfaces."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image


def test_c2_aquagain_shape_dtype_and_range() -> None:
    torch = pytest.importorskip("torch")
    module = pytest.importorskip("ai.aqualens.aquagain")

    layer = module.AquaGain()
    sample = torch.rand(2, 3, 32, 48, dtype=torch.float32)
    result = layer(sample)
    assert result.shape == sample.shape
    assert result.dtype == sample.dtype
    assert torch.isfinite(result).all()
    assert result.min() >= 0 and result.max() <= 1


def test_c2_scatteraug_shape_dtype_and_seeded_determinism() -> None:
    module = pytest.importorskip("ai.aqualens.scatteraug")
    image = np.full((24, 32, 3), 96, dtype=np.uint8)
    first = module.scatter_aug(image, np.random.default_rng(123), p=1.0)
    second = module.scatter_aug(image, np.random.default_rng(123), p=1.0)
    assert first.shape == image.shape
    assert first.dtype == np.uint8
    np.testing.assert_array_equal(first, second)


def test_c2_pico_preprocess_returns_rgb_uint8() -> None:
    module = pytest.importorskip("ai.preprocessing.pico")
    source = Image.new("RGB", (640, 640), color=(12, 80, 170))
    encoded = BytesIO()
    source.save(encoded, format="JPEG")

    result = module.pico_preprocess(encoded.getvalue(), size=128)
    assert result.shape == (128, 128, 3)
    assert result.dtype == np.uint8
