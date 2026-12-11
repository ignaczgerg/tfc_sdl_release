"""Film detection: U-Net segmentation and the mask-guided ResNet-50 classifier.

Run from the repository root:  python -m pytest tests/test_film_detection.py -q
The last two tests need the checkpoints in weights/ and are skipped without them.
"""
import shutil
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
smp = pytest.importorskip("segmentation_models_pytorch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "film_detection"))
import predict
from model import PretrainedModel

EXAMPLE = ROOT / "examples/vial_images/example_vial.tiff"
UNET = ROOT / "weights/film_unet_resnet34.pth"
CLASSIFIER = ROOT / "weights/film_classifier_resnet50.pt"
needs_weights = pytest.mark.skipif(not (UNET.is_file() and CLASSIFIER.is_file()),
                                   reason="film checkpoints not downloaded")


def test_classifier_forward():
    model = PretrainedModel(num_classes=3, pretrained_path=None).eval()
    with torch.no_grad():
        out = model((torch.rand(1, 1, 64, 64), torch.rand(1, 2, 64, 64)))
    assert out.shape == (1, 3)


def test_unet_forward():
    unet = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                    in_channels=1, classes=2, activation=None).eval()
    with torch.no_grad():
        out = unet(torch.rand(1, 1, 64, 64))
    assert out.shape == (1, 2, 64, 64)


@needs_weights
def test_segmentation_finds_liquid_and_film():
    seg_model, _ = predict.load_models(str(UNET), str(CLASSIFIER), torch.device("cpu"))
    img, mask = predict.full_frame_tensors(EXAMPLE, seg_model, "cpu")
    assert img.shape == (1, 1200, 1920) and mask.shape == (2, 1200, 1920)
    assert mask[0].sum() > 0 and mask[1].sum() > 0  # liquid, film


@needs_weights
def test_example_vial_is_film_positive(tmp_path):
    shutil.copy(EXAMPLE, tmp_path)
    seg_model, cls_model = predict.load_models(str(UNET), str(CLASSIFIER), torch.device("cpu"))
    total, film_count, _ = predict.predict_folder(tmp_path, seg_model, cls_model, "cpu")
    assert (total, film_count) == (1, 1)
