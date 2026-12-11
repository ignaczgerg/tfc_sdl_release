"""Vial detection: frame pre-processing and the TFLite classifier (no camera needed).

Run from the repository root:  python -m pytest tests/test_vial_detection.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vial_detection"))

# detect.py needs one TFLite interpreter: tflite_runtime, ai_edge_litert or tensorflow
detect = pytest.importorskip("detect")


def test_preprocess_image():
    frame = np.array(Image.open(ROOT / "examples/vial_images/example_vial.tiff"))
    x = detect.preprocess_image(frame)
    assert x.shape == (1, 30, 48, 1)
    assert x.dtype == np.float32
    assert 0.0 <= x.min() <= x.max() <= 1.0


def test_classifier_returns_probability():
    classifier = detect.VialClassifier(str(ROOT / "weights/vial_cnn.tflite"))
    frame = np.random.default_rng(0).integers(0, 256, (1200, 1920), dtype=np.uint8)
    p = classifier.predict(detect.preprocess_image(frame))
    assert 0.0 <= p <= 1.0


def test_create_model_shapes():
    pytest.importorskip("tensorflow")
    import train
    model = train.create_model(30, 48)
    assert model.input_shape == (None, 30, 48, 1)
    assert model.output_shape == (None, 1)
