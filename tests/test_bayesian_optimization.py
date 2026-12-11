"""Quick checks of the Bayesian-optimization code. Run from the repository root: pytest tests"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # the matrices are small; BLAS threads only slow the fit

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bayesian_optimization"))

import bo
from kernels import TanimotoKernel

DATA = ROOT / "bayesian_optimization" / "data"
REACTIONS = pd.read_csv(DATA / "closed_loop_reactions.csv")
CHEMICAL_SPACE = pd.read_csv(DATA / "chemical_space.csv")


def test_fingerprint_encoding():
    x = bo.encode_reaction("Nc1ccccc1N", "O=C(Cl)c1ccccc1", n_bits=1024)
    assert x.shape == (2048,)
    assert set(np.unique(x)) == {0, 1}


def test_tanimoto_kernel():
    X = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 1, 1]])
    K = TanimotoKernel(input_dim=4).K(X)
    assert np.allclose(K, K.T)
    assert np.allclose(np.diag(K), 1.0)
    assert np.isclose(K[0, 1], 1 / 3) and K[0, 2] == 0


def test_bernoulli_entropy():
    h = bo.bernoulli_entropy(np.array([0.01, 0.5, 0.99]))
    assert np.isclose(h[1], np.log(2), atol=1e-6)
    assert h[0] < h[1] > h[2]


def test_trained_model_predicts():
    model = bo.load_gp(ROOT / "weights" / "gp_classifier_iter_36.pkl")
    scaler = bo.load_scaler(ROOT / "weights" / "gp_scaler_iter_36.pkl")
    X_fp, X_numeric, y = bo.build_training_set(REACTIONS, CHEMICAL_SPACE, n_bits=1024)
    assert model.X.shape[0] == len(y) == 145
    probs, _ = model.predict(np.hstack([X_fp, scaler.transform(X_numeric)]))
    assert probs.min() >= 0 and probs.max() <= 1
    assert probs[y == 1].mean() > probs[y == 0].mean()


def test_propose_batch():
    bo.set_seed(42)
    suggestions, _ = bo.propose_batch(REACTIONS, CHEMICAL_SPACE, bo.Config())
    assert len(suggestions) == 4
    assert (suggestions["Iteration"] == 37).all()
    assert suggestions["ExpectedOutcome"].between(0, 1).all()
    monomers = pd.concat([suggestions["BarcodeA"], suggestions["BarcodeB"]])
    assert monomers.value_counts().max() <= 2
