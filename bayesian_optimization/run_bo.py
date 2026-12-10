#!/usr/bin/env python3
"""Run one Bayesian-optimization step: fit the GP on finished reactions, propose the next batch.

Example
-------
python run_bo.py \
    --reactions data/closed_loop_reactions.csv \
    --chemical-space data/chemical_space.csv \
    --out-dir outputs

The suggested reactions are written to <out-dir>/iteration_<N>.csv. Once their outcome is
known (film = 1, no film = 0), append them with a RealOutcome value to the reactions file
and run the script again for the next iteration.
"""
import argparse
import os

import pandas as pd

from bo import Config, propose_batch, save_models, set_seed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reactions", default="data/closed_loop_reactions.csv",
                   help="CSV with finished reactions (needs a RealOutcome column)")
    p.add_argument("--chemical-space", default="data/chemical_space.csv")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--n-candidates", type=int, default=100)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-models", action="store_true", help="pickle the fitted GP and scaler")
    args = p.parse_args()

    set_seed(args.seed)
    reactions = pd.read_csv(args.reactions)
    chemical_space = pd.read_csv(args.chemical_space)
    config = Config(n_candidates=args.n_candidates, top_k=args.top_k, beta=args.beta)

    suggestions, models = propose_batch(reactions, chemical_space, config)
    iteration = int(suggestions["Iteration"].iloc[0])

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, f"iteration_{iteration}.csv")
    suggestions.to_csv(out_csv, index=False)
    if args.save_models:
        save_models(models, args.out_dir, iteration)

    cols = ["BarcodeA", "BarcodeB", "ConcentrationA", "ConcentrationB", "Temperature", "Time",
            "AdditiveName", "AdditiveConcentration", "ExpectedOutcome", "Uncertainty", "UCB_score"]
    print(suggestions[cols].to_string(index=False))
    print(f"\nWrote {out_csv}")


if __name__ == "__main__":
    main()
