# Self-driving laboratory for interfacial polymerization

Code and trained models for the three machine-learning components of the platform:

Weights can be downloaded from Zenodo: 

| Folder | Question | Model |
|---|---|---|
| `bayesian_optimization/` | Which reactions to run next? | Gaussian-process classifier with a Tanimoto + RBF kernel |
| `film_detection/` | Did a film form at the interface? | U-Net (ResNet-34) segmentation + mask-guided ResNet-50 classifier |
| `vial_detection/` | Is a vial in front of the camera? | Small CNN (TensorFlow Lite) |

This release covers the models only, not the robotic closed loop, which needs the hardware.
All scripts read and write local files (CSV tables and image folders).

## Installation

```bash
conda create -n sdl python=3.12
conda activate sdl
pip install -r requirements.txt
```

`GPy` requires `numpy<2`. Training the vial detector needs TensorFlow and running it live
needs `pypylon`; install those in a separate environment.

## Weights

The Bayesian-optimization model (`gp_classifier_iter_36.pkl`, `gp_scaler_iter_36.pkl`, after
36 closed-loop iterations) and the vial detector (`vial_cnn.tflite`, `vial_cnn.h5`) are in
`weights/`. The two film-detection checkpoints are too large for git: download them from the
data repository and place them in `weights/` as `film_unet_resnet34.pth` (98 MB) and
`film_classifier_resnet50.pt` (271 MB).

## Quick check

```bash
# 1. run the tests: kernel, one optimization step, trained GP, film segmentation and
#    classification on the example image, vial classifier
pytest

# 2. one Bayesian-optimization step on the 145 real reactions: prints the next four
#    suggested reactions and writes outputs/iteration_37.csv
cd bayesian_optimization
OMP_NUM_THREADS=1 python run_bo.py

# 3. score every reaction of the campaign with the trained GP, then compare the predictions
#    made at proposal time with the outcomes (prints: 40 films in 144 reactions, AUC 0.8)
python predict_with_trained_model.py --out outputs/predictions.csv
python -c "import pandas as pd; from sklearn.metrics import roc_auc_score; d = pd.read_csv('data/closed_loop_reactions.csv').query('Iteration > 0'); print(d.RealOutcome.sum(), 'films in', len(d), 'reactions, AUC', round(roc_auc_score(d.RealOutcome, d.ExpectedOutcome), 2))"

# 4. film detection on the example vial image: prints the verdict and writes the liquid and
#    film masks next to the image
cd ../film_detection
python predict.py --image-dir ../examples/vial_images --save-masks
```

5\. Read the models: the kernel is in `bayesian_optimization/kernels.py`, the GP, acquisition
function and batch selection in `bayesian_optimization/bo.py`, the film classifier in
`film_detection/model.py` and the vial network in `vial_detection/train.py`.

Tests and step 4 need the two film checkpoints; without them those tests are skipped, as is
the one test that needs TensorFlow.

## 1. Bayesian optimization

A reaction is described by the Morgan fingerprints (radius 2, 1024 bits) of the two monomers
and five process parameters (both concentrations, temperature, time, additive concentration).
A GP classifier with the kernel `Tanimoto(fingerprints) + RBF(process parameters)` predicts
the probability `P` of film formation. Candidates are ranked by
`(P + beta * H[P]) * P(temperature feasible) * P(time feasible)`, where `H` is the entropy of
the predicted outcome, and the batch holds at most two reactions per monomer.

`run_bo.py` proposes the next batch from a reactions table (`--reactions`, `--chemical-space`);
`predict_with_trained_model.py` scores reactions with the trained model of the campaign.

`data/chemical_space.csv` lists the monomers and additives (SMILES, solubility, concentration
range). `data/closed_loop_reactions.csv` holds the seed reaction and the 144 closed-loop
reactions with the prediction at proposal time (`ExpectedOutcome`, `Uncertainty`,
`UCB_score`) and the observed outcome (`RealOutcome`, 1 = film).

## 2. Film detection

`predict.py` segments every image of a reaction folder into liquid and film regions and
classifies it into three classes (class 1 = film). The reaction is film-positive when more
than half of its images are.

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

A small CNN on 48 x 30 pixel grayscale frames. `detect.py` reads frames from a Basler camera
and keeps up to 20 frames that show a vial. Without a camera, the tests run the
preprocessing and the released classifier.

```bash
cd vial_detection
python train.py --data_dir data/train            # folders no_vial/ and vial/
python convert_to_tflite.py --model vial_cnn.keras --out vial_cnn.tflite
python detect.py --model ../weights/vial_cnn.tflite --output_dir vial_images/reaction_001
```
