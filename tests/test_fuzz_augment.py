"""Property-based (fuzz) tests for trainer.augment_image."""
import importlib.util
import os
import pathlib
import tempfile

from hypothesis import HealthCheck, given, settings, strategies as st
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_trainer():
    # trainer.py creates data/augment/train at import time, so import it from a temp dir.
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            spec = importlib.util.spec_from_file_location("trainer_under_test", ROOT / "trainer.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        finally:
            os.chdir(old)
    return module


trainer = _load_trainer()


@st.composite
def rgb_images(draw):
    width = draw(st.integers(min_value=1, max_value=48))
    height = draw(st.integers(min_value=1, max_value=48))
    pixels = draw(st.binary(min_size=width * height * 3, max_size=width * height * 3))
    return Image.frombytes("RGB", (width, height), pixels)


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(rgb_images())
def test_augment_image_keeps_size_and_mode(img):
    out = trainer.augment_image(img)
    assert out.size == img.size
    assert out.mode == "RGB"


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(rgb_images())
def test_augment_image_does_not_change_input(img):
    before = img.tobytes()
    trainer.augment_image(img)
    assert img.tobytes() == before
