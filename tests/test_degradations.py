import numpy as np
import pytest

from src.data.degradations import DEGRADATIONS


@pytest.fixture
def img():
    return np.random.default_rng(1).integers(60, 255, (48, 64, 3), dtype=np.uint8)


@pytest.mark.parametrize("name", list(DEGRADATIONS))
def test_deterministic_and_shape(name, img):
    a = DEGRADATIONS[name](img, np.random.default_rng(5))
    b = DEGRADATIONS[name](img, np.random.default_rng(5))
    assert a.shape == img.shape and a.dtype == np.uint8
    assert np.array_equal(a, b)


def test_low_light_darker(img):
    assert DEGRADATIONS["low_light"](img, np.random.default_rng(0)).mean() < img.mean()


def test_motion_blur_smooths(img):
    out = DEGRADATIONS["motion_blur"](img, np.random.default_rng(0))
    assert out.std() < img.std()
