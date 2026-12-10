"""Settings shared by the film-detection scripts.

Paths can be overridden with environment variables so that no machine-specific
locations have to be written into the code.
"""
import os

# root folder with the labelled vial images (one sub-folder per experiment)
base_dir = os.environ.get("FILM_DATA_DIR", "data/vial_images/")
# folder for the pre-computed (image, mask) tensors used to train the classifier
CACHE_PATH = os.environ.get("FILM_CACHE_DIR", "data/cached_tensors/")
# RadImageNet ResNet-50 backbone, only needed to train the classifier from scratch
pretrained_path = os.environ.get("RADIMAGENET_RESNET50", "RadImageNet_pytorch/ResNet50.pt")

target_size = (1920, 1200)  # (width, height)
batch_size = 14
num_classes = 3
epochs = 15
validation_split = 0.2
binary_classes = False
NUMBER_IMAGES_PER_EXPERIMENT = 5
