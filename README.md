# Self-driving laboratory for interfacial polymerization: models and code

Code and trained models for the three machine-learning components of the platform:

| Folder | Component | Model |
|---|---|---|
| `bayesian_optimization/` | Selection of the next reactions | Gaussian-process classifier with a hybrid Tanimoto + RBF kernel |
| `film_detection/` | Did a film form at the interface? | U-Net (ResNet-34 encoder) segmentation + mask-guided ResNet-50 classifier (RadImageNet initialisation) |
| `vial_detection/` | Is a vial in front of the camera? | Small convolutional network (TensorFlow Lite) |

Trained weights are in `weights/`, example input in `examples/`.

The code is independent of any particular robot or computing infrastructure: all scripts
read and write local files (CSV tables and image folders).

## Installation

```bash
conda create -n sdl python=3.12
conda activate sdl
pip install -r requirements.txt
```

`GPy` requires `numpy<2`. The vial-detection scripts need TensorFlow (and `pypylon` for the
camera) and are best installed in a separate environment.

## Weights

| File | Used by | Size |
|---|---|---|
| `weights/gp_classifier_iter_36.pkl`, `weights/gp_scaler_iter_36.pkl` | Bayesian optimization (model after 36 closed-loop iterations) | 3 MB |
| `weights/film_unet_resnet34.pth` | Film detection, segmentation | 98 MB |
| `weights/film_classifier_resnet50.pt` | Film detection, classification | 271 MB |
| `weights/vial_cnn.tflite`, `weights/vial_cnn.h5` | Vial detection | 0.7 MB / 8.5 MB |

The two film-detection checkpoints are too large for git and are excluded through
`.gitignore`; download them from the data repository and place them in `weights/`.

## 1. Bayesian optimization

A reaction is described by the Morgan fingerprints (radius 2, 1024 bits each) of the aqueous
and the organic monomer and by five process parameters (both monomer concentrations,
temperature, time, additive concentration). A GP classifier (Laplace approximation) with the
kernel `Tanimoto(fingerprints) + RBF(process parameters)` predicts the probability `P` of film
formation. Candidates are ranked by

```
acquisition = (P + beta * H[P]) * P(temperature feasible) * P(time feasible)
```

where `H[P] = -P ln P - (1 - P) ln(1 - P)` is the entropy of the predicted outcome
("uncertainty") and the feasibility terms come from two auxiliary GP classifiers. The best
candidates are chosen under a diversity rule (at most two reactions per monomer in a batch).

```bash
cd bayesian_optimization

# propose the next batch from all finished reactions
python run_bo.py --reactions data/closed_loop_reactions.csv --chemical-space data/chemical_space.csv

# score reactions with the trained model of the campaign
python predict_with_trained_model.py
```

Data:

- `data/chemical_space.csv`: monomers and additives with SMILES, solubility and the allowed
  concentration range.
- `data/closed_loop_reactions.csv`: the seed reaction and the 144 closed-loop reactions
  (36 iterations of four) with the model's prediction at proposal time (`ExpectedOutcome`,
  `Uncertainty`, `UCB_score`) and the observed outcome (`RealOutcome`, 1 = film).

## 2. Film detection

```bash
cd film_detection
python predict.py --image-dir ../examples/vial_images
```

`predict.py` segments every image of a reaction folder into liquid and film regions,
classifies it into three classes (class 1 = film formed; classes 0 and 2 count as
film-negative), and labels the reaction film-positive when more than half of the images
are film-positive.

Training from labelled images:

```bash
# 1. U-Net; expects masked_images.csv files (image, film_mask, liquid_mask) below the data folder
python train_unet.py --base_dir data/vial_images --epochs 15 --batch_size 16

# 2. list the labelled images (location_and_class.csv files) and split them
python build_manifest.py --base_dir data/vial_images --out_csv data/manifest.csv
python split_manifest.py --manifest data/manifest.csv --out_dir data

# 3. segment all images once and cache the tensors
python cache_masks.py --csvs data/train.csv data/val.csv data/test.csv --unet_ckpt runs/unet/unet_best.pth

# 4. classifier; needs the RadImageNet ResNet-50 weights (RadImageNet_pytorch/ResNet50.pt)
python train_classifier.py --ternary_classes
```

Paths are set in `config.py` or with the environment variables `FILM_DATA_DIR`,
`FILM_CACHE_DIR` and `RADIMAGENET_RESNET50`. The RadImageNet weights are not redistributed
here; obtain them from the RadImageNet project.

## 3. Vial detection

```bash
cd vial_detection
python train.py --data_dir data/train            # folders no_vial/ and vial/
python convert_to_tflite.py --model vial_cnn.keras --out vial_cnn.tflite
python detect.py --model ../weights/vial_cnn.tflite --output_dir vial_images/reaction_001
```

`detect.py` reads frames from a Basler camera, keeps the frames that show a vial and stores
up to 20 images per folder. The network takes 48 x 30 pixel grayscale frames.
