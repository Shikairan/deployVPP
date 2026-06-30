import pytest
import torch

from traindata2json.vae.preprocess import (
    D405_RGB,
    D435_RGB,
    PAD_VALUE_NORM,
    preprocess_by_camera,
    preprocess_d405,
    preprocess_d435,
)


def _dummy_batch() -> torch.Tensor:
    return torch.randn(2, 3, 720, 1280)


def test_preprocess_d435_shape():
    x = _dummy_batch()
    y = preprocess_d435(x)
    assert y.shape == (2, 3, 256, 256)


def test_preprocess_d405_shape_and_pad():
    x = _dummy_batch()
    y = preprocess_d405(x)
    assert y.shape == (2, 3, 256, 256)

    # pad before resize: top/bottom rows are black (-1 in norm space)
    padded = torch.nn.functional.pad(
        x, (0, 0, 280, 280), value=PAD_VALUE_NORM
    )
    assert padded.shape == (2, 3, 1280, 1280)


def test_preprocess_by_camera_branches():
    x = _dummy_batch()
    assert preprocess_by_camera(x, D435_RGB).shape == (2, 3, 256, 256)
    assert preprocess_by_camera(x, D405_RGB).shape == (2, 3, 256, 256)


def test_preprocess_wrong_size_raises():
    x = torch.randn(1, 3, 480, 640)
    with pytest.raises(ValueError, match="1280x720"):
        preprocess_d435(x)


def test_preprocess_unknown_camera():
    with pytest.raises(ValueError, match="unknown camera"):
        preprocess_by_camera(_dummy_batch(), "cam_unknown")
