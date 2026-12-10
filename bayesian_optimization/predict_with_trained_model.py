#!/usr/bin/env python3
"""Score reactions with the trained GP classifier from the closed-loop campaign.

Example
-------
python predict_with_trained_model.py \
    --model ../weights/gp_classifier_iter_36.pkl \
    --scaler ../weights/gp_scaler_iter_36.pkl \
    --reactions data/closed_loop_reactions.csv

For every row the script prints the predicted film probability and the Bernoulli entropy
("uncertainty") used in the acquisition function.
"""
import argparse

import numpy as np
import pandas as pd

from bo import NUMERIC_COLUMNS, bernoulli_entropy, encode_reaction, load_gp, load_scaler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="../weights/gp_classifier_iter_36.pkl")
    p.add_argument("--scaler", default="../weights/gp_scaler_iter_36.pkl")
    p.add_argument("--reactions", default="data/closed_loop_reactions.csv")
    p.add_argument("--chemical-space", default="data/chemical_space.csv")
    p.add_argument("--n-bits", type=int, default=1024)
    p.add_argument("--out", default=None, help="optional CSV to write the predictions to")
    args = p.parse_args()

    model = load_gp(args.model)
    scaler = load_scaler(args.scaler)
    reactions = pd.read_csv(args.reactions)
    smiles = pd.read_csv(args.chemical_space).set_index("Barcode")["SMILES"].to_dict()

    X_fp = np.array([encode_reaction(smiles[a], smiles[b], args.n_bits)
                     for a, b in zip(reactions["BarcodeA"], reactions["BarcodeB"])])
    X_num = scaler.transform(reactions[NUMERIC_COLUMNS].to_numpy(dtype=float))
    probs, _ = model.predict(np.hstack([X_fp, X_num]))
    probs = probs.flatten()

    out = reactions.copy()
    out["PredictedFilmProbability"] = probs
    out["Uncertainty"] = bernoulli_entropy(probs)
    print(out.to_string(index=False))
    if args.out:
        out.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
