"""Hybrid-kernel Gaussian-process Bayesian optimization of interfacial polymerization.

A GP classifier predicts the probability of film formation from
  * Morgan fingerprints of the two monomers (Tanimoto kernel), and
  * five process parameters: both monomer concentrations, temperature,
    reaction time and additive concentration (RBF kernel on min-max scaled values).

Candidates are ranked with
    acquisition = (P + beta * H[P]) * P(temperature feasible) * P(time feasible)
where H[P] is the Bernoulli entropy of the predicted film probability.

All input and output is done through CSV files and pandas DataFrames.
"""
from __future__ import annotations

import os
import pickle
import random
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Tuple

import GPy
import numpy as np
import pandas as pd
from GPy.inference.latent_function_inference import Laplace
from GPy.kern import RBF
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.preprocessing import MinMaxScaler

from kernels import TanimotoKernel

SEED = 42

NUMERIC_COLUMNS = ["ConcentrationA", "ConcentrationB", "Temperature", "Time", "AdditiveConcentration"]
SOLVENT_A_CAS = "7732-18-5"  # water
SOLVENT_B_CAS = "108-88-3"   # toluene


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


@dataclass
class Config:
    n_candidates: int = 100
    top_k: int = 4
    n_bits: int = 1024
    beta: float = 1.0
    temperature_range: Tuple[float, float] = (20, 50)
    time_range: Tuple[float, float] = (1, 60)
    additive_conc_range: Tuple[float, float] = (0.01, 0.04)
    valid_additives: List[str] = field(
        default_factory=lambda: ["No_additive", "NaOH", "DBU", "TEA", "CsCO3"])
    allowed_monomers: List[str] = field(
        default_factory=lambda: ["CJ13", "CB31", "CB174", "CA177", "DB8", "DC13",
                                 "DB106", "CA147", "CA64", "CK20", "DC84", "DC67",
                                 "CI42", "CA221", "DC68", "CA206", "CA94", "CI107",
                                 "CH30", "CO14", "CQ50", "CK58", "CB3", "CB137",
                                 "CB181", "CP33"])
    max_temperature: float = 40.0   # cap for temperature feasibility
    max_time: float = 30.0          # cap for time feasibility
    max_per_monomer: int = 2        # diversity rule within one batch


# --------------------------------------------------------------------------- #
# featurization
# --------------------------------------------------------------------------- #
def mol_to_fp(smiles: str, radius: int = 2, n_bits: int = 1024) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=int)
    Chem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def encode_reaction(smiles_a: str, smiles_b: str, n_bits: int) -> np.ndarray:
    return np.concatenate([mol_to_fp(smiles_a, n_bits=n_bits), mol_to_fp(smiles_b, n_bits=n_bits)])


def volume_calculator(c_target: float, c_stock: float, target_volume: float = 1.0) -> float:
    if c_target >= c_stock:
        print(f"Target concentration {c_target} is greater than stock concentration {c_stock}. "
              f"Returning 95% of stock concentration.")
        return c_stock * 0.95
    return (c_target * target_volume) / c_stock


# --------------------------------------------------------------------------- #
# model fitting
# --------------------------------------------------------------------------- #
@dataclass
class FittedModels:
    film_gp: GPy.models.GPClassification
    feas_temp_gp: GPy.models.GPClassification
    feas_time_gp: GPy.models.GPClassification
    scaler: MinMaxScaler
    X_fp: np.ndarray


def build_training_set(reactions: pd.DataFrame, chemical_space: pd.DataFrame, n_bits: int):
    """Return (fingerprints, raw numeric features, outcomes) for finished reactions."""
    smiles = chemical_space.set_index("Barcode")["SMILES"].to_dict()
    done = reactions.dropna(subset=["RealOutcome"])
    done = done[done["BarcodeA"].isin(smiles) & done["BarcodeB"].isin(smiles)]
    if done.empty:
        raise ValueError("No training data available.")
    X_fp = np.array([encode_reaction(smiles[a], smiles[b], n_bits)
                     for a, b in zip(done["BarcodeA"], done["BarcodeB"])])
    X_numeric = done[NUMERIC_COLUMNS].to_numpy(dtype=float)
    y = done["RealOutcome"].to_numpy(dtype=float).reshape(-1, 1)
    return X_fp, X_numeric, y


def fit_models(reactions: pd.DataFrame, chemical_space: pd.DataFrame, config: Config) -> FittedModels:
    X_fp, X_numeric, y_train = build_training_set(reactions, chemical_space, config.n_bits)

    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_numeric_scaled = scaler.fit_transform(X_numeric)
    X_combined = np.hstack([X_fp, X_numeric_scaled])

    fp_kernel = TanimotoKernel(input_dim=X_fp.shape[1], active_dims=np.arange(X_fp.shape[1]))
    num_kernel = RBF(input_dim=X_numeric_scaled.shape[1],
                     active_dims=np.arange(X_fp.shape[1], X_combined.shape[1]))
    kernel = fp_kernel + num_kernel

    film_gp = GPy.models.GPClassification(X_combined, y_train, kernel=kernel,
                                          inference_method=Laplace())
    film_gp.optimize(messages=False)

    # feasibility classifiers: was the reaction within the temperature / time caps?
    y_temp_ok = (X_numeric[:, 2] <= config.max_temperature).astype(int).reshape(-1, 1)
    y_time_ok = (X_numeric[:, 3] <= config.max_time).astype(int).reshape(-1, 1)

    feas_temp_gp = GPy.models.GPClassification(X_combined, y_temp_ok,
                                               kernel=RBF(input_dim=X_combined.shape[1]))
    feas_temp_gp.optimize()
    feas_time_gp = GPy.models.GPClassification(X_combined, y_time_ok,
                                               kernel=RBF(input_dim=X_combined.shape[1]))
    feas_time_gp.optimize()

    return FittedModels(film_gp, feas_temp_gp, feas_time_gp, scaler, X_fp)


# --------------------------------------------------------------------------- #
# acquisition
# --------------------------------------------------------------------------- #
def bernoulli_entropy(probs: np.ndarray, epsilon: float = 1e-9) -> np.ndarray:
    return -probs * np.log(probs + epsilon) - (1 - probs) * np.log(1 - probs + epsilon)


def acquisition(models: FittedModels, X_cand: np.ndarray, beta: float):
    probs, _ = models.film_gp.predict(X_cand)
    probs = probs.flatten()
    uncertainty = bernoulli_entropy(probs)
    ucb = probs + beta * uncertainty
    p_temp_feas, _ = models.feas_temp_gp.predict(X_cand)
    p_time_feas, _ = models.feas_time_gp.predict(X_cand)
    p_feas = (p_temp_feas * p_time_feas).flatten()
    return probs, uncertainty, ucb, ucb * p_feas


def sample_candidates(chemical_space: pd.DataFrame, scaler: MinMaxScaler, config: Config):
    """Draw random monomer pairs and process conditions from the design space."""
    cs = chemical_space.set_index("Barcode")
    barcodes_a = cs.index[cs["MonomerType"] == "A"].tolist()
    barcodes_b = cs.index[cs["MonomerType"] == "B"].tolist()
    pairs = [(a, b) for a in barcodes_a for b in barcodes_b if a != b]
    if not pairs:
        raise ValueError("No valid A/B monomer pairs available.")
    pairs = random.choices(pairs, k=config.n_candidates)

    candidates, metadata = [], []
    for a, b in pairs:
        conc_a = round(np.random.uniform(cs.at[a, "MinRange"], cs.at[a, "MaxRange"]), 4)
        conc_b = round(np.random.uniform(cs.at[b, "MinRange"], cs.at[b, "MaxRange"]), 4)
        temp = round(np.random.uniform(*config.temperature_range), 1)
        t = round(np.random.uniform(*config.time_range), 1)
        additive = random.choice(config.valid_additives)
        adc = 0.0 if additive == "No_additive" else round(
            np.random.uniform(*config.additive_conc_range), 3)

        candidates.append(np.hstack([
            encode_reaction(cs.at[a, "SMILES"], cs.at[b, "SMILES"], config.n_bits),
            scaler.transform([[conc_a, conc_b, temp, t, adc]])[0],
        ]))
        metadata.append((a, b, conc_a, conc_b, temp, t, additive, adc))
    return np.array(candidates), metadata


def select_diverse(ranking, metadata, config: Config, exclude_monomers: Optional[set] = None):
    """Walk down the ranking, keeping at most `max_per_monomer` reactions per monomer."""
    selected, counts, seen_pairs = [], defaultdict(int), set()
    exclude_monomers = exclude_monomers or set()

    for idx in ranking:
        a, b = metadata[idx][0], metadata[idx][1]
        if a not in config.allowed_monomers:
            warnings.warn(f"Monomer A {a} not in allowed_monomers; skipping.")
            continue
        if b not in config.allowed_monomers:
            warnings.warn(f"Monomer B {b} not in allowed_monomers; skipping.")
            continue
        if a in exclude_monomers:
            continue
        if (a, b) in seen_pairs:
            continue
        if counts[a] >= config.max_per_monomer or counts[b] >= config.max_per_monomer:
            continue

        selected.append(idx)
        seen_pairs.add((a, b))
        counts[a] += 1
        counts[b] += 1
        if len(selected) == config.top_k:
            break

    if len(selected) < config.top_k:
        raise RuntimeError(
            f"Could only select {len(selected)} of {config.top_k} under the diversity rules")
    return selected


# --------------------------------------------------------------------------- #
# one optimization step
# --------------------------------------------------------------------------- #
def propose_batch(reactions: pd.DataFrame, chemical_space: pd.DataFrame,
                  config: Optional[Config] = None):
    """Fit the models on finished reactions and return (suggestions, fitted models).

    `reactions` needs the columns BarcodeA, BarcodeB, ConcentrationA, ConcentrationB,
    Temperature, Time, AdditiveConcentration, RealOutcome and Iteration.
    `chemical_space` needs Barcode, SMILES, MonomerType (A / B / Additive), SubstanceCAS,
    ContainerName, SolubilityWater, SolubilityToluene, MinRange and MaxRange.
    """
    config = config or Config()
    models = fit_models(reactions, chemical_space, config)

    X_cand, metadata = sample_candidates(chemical_space, models.scaler, config)
    probs, uncertainty, ucb, alpha = acquisition(models, X_cand, config.beta)

    iteration = int(reactions["Iteration"].max() if len(reactions) else 0) + 1
    ranking = np.argsort(alpha)[::-1]
    top_idx = select_diverse(ranking, metadata, config)

    # temperature and time are averaged over the selected candidates, so one batch
    # runs at a single temperature and time
    avg_temp = np.mean([metadata[i][4] for i in top_idx])
    avg_time = np.mean([metadata[i][5] for i in top_idx])

    cs = chemical_space.set_index("Barcode")
    now = datetime.now().isoformat()
    rows = []
    for rank, i in enumerate(top_idx):
        ba, bb, ca, cb, _, _, additive, adc = metadata[i]

        stock_a = cs.at[ba, "SolubilityWater"]
        stock_b = cs.at[bb, "SolubilityToluene"]
        stock_additive = 0.1
        if additive != "No_additive":
            match = chemical_space[chemical_space["SubstanceCAS"] == additive]
            if len(match) and pd.notna(match["SolubilityWater"].iloc[0]):
                stock_additive = match["SolubilityWater"].iloc[0]

        vol_a = volume_calculator(ca, stock_a)
        vol_b = volume_calculator(cb, stock_b)
        vol_additive = volume_calculator(adc, stock_additive)

        solvent_a = 1.0 - vol_a - vol_additive
        if solvent_a < 0:
            warnings.warn(f"Solvent A volume is negative: {solvent_a}. Adjusting to 0.0 mL.")
            vol_additive = 1.0 - vol_a
            adc = vol_additive / 1.0
            solvent_a = 0.0
        solvent_b = 1.0 - vol_b
        if solvent_b < 0:
            warnings.warn(f"Solvent B volume is negative: {solvent_b}. Adjusting to 0.0 mL.")
            solvent_b = 0.0

        rows.append({
            "BarcodeA": ba, "MonomerA": cs.at[ba, "SubstanceCAS"],
            "ConcentrationA": ca, "MonomerAVolume": vol_a,
            "BarcodeB": bb, "MonomerB": cs.at[bb, "SubstanceCAS"],
            "ConcentrationB": cb, "MonomerBVolume": vol_b,
            "Temperature": avg_temp, "Time": avg_time,
            "SolventA": SOLVENT_A_CAS, "SolventAVolume": solvent_a,
            "SolventB": SOLVENT_B_CAS, "SolventBVolume": solvent_b,
            "AdditiveName": additive, "AdditiveConcentration": adc,
            "AdditiveVolume": vol_additive,
            "ExpectedOutcome": float(probs[i]), "ReactionDate": now, "Iteration": iteration,
            "UCB_score": float(ucb[i]), "Uncertainty": float(uncertainty[i]),
            "Acquisition_rank": rank + 1,
        })
    return pd.DataFrame(rows), models


# --------------------------------------------------------------------------- #
# persistence of trained models
# --------------------------------------------------------------------------- #
class _ModelUnpickler(pickle.Unpickler):
    """Resolve the Tanimoto kernel to this package regardless of where it was pickled."""

    def find_class(self, module, name):
        if name == "TanimotoKernel":
            return TanimotoKernel
        return super().find_class(module, name)


def load_gp(path: str):
    with open(path, "rb") as fh:
        return _ModelUnpickler(fh).load()


def load_scaler(path: str) -> MinMaxScaler:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def save_models(models: FittedModels, out_dir: str, iteration: int) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"gp_classifier_iter_{iteration}.pkl"), "wb") as fh:
        pickle.dump(models.film_gp, fh)
    with open(os.path.join(out_dir, f"gp_scaler_iter_{iteration}.pkl"), "wb") as fh:
        pickle.dump(models.scaler, fh)
