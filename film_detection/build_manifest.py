#!/usr/bin/env python3
"""Generate a manifest CSV listing N best frames per tube-level folder.

For each location_and_class.csv under base_dir:
  1. (Optionally) filter by experiment-level subfolder (--include_folders)
  2. Read each CSV row: map each tube_folder (parent of image path) → class & store first raw image
  3. Deduplicate tube_folder entries (keep one class + original image)
  4. In parallel, for each tube_folder choose top N frames (or original if N=1)
  5. Write `absolute_image_path,class_id` for each selected frame to out_csv
"""
import random
import csv
import argparse
import logging
from glob import glob
from pathlib import Path
from multiprocessing import cpu_count
from multiprocessing.dummy import Pool as ThreadPool

from config import NUMBER_IMAGES_PER_EXPERIMENT, base_dir as DEFAULT_BASE_DIR

# Optional path rewrite: if the location_and_class.csv files were written on another
# machine, the leading OLD_BASE of every stored image path is replaced by NEW_BASE.
OLD_BASE = ""
NEW_BASE = ""
VALID_EXT = {".tiff"}


def _remap(path: str) -> str:
    return path.replace(OLD_BASE, NEW_BASE) if OLD_BASE else path

def _process_tube(args):
    """Process one tube folder: return selected frames and class."""
    tube_folder, cls, orig_img = args

    orig_img = _remap(orig_img)

    N = NUMBER_IMAGES_PER_EXPERIMENT
    # if just one per experiment, return the original and be done
    if N == 1:
        return [(orig_img, cls)] if Path(orig_img).suffix.lower() in VALID_EXT else []

    if 'iter' in tube_folder:
        all_imgs = sorted(glob(str(Path(tube_folder) / "*.tiff")))
        all_imgs = [_remap(p) for p in all_imgs]
        rows = [(img_path, cls) for img_path in all_imgs if Path(img_path).suffix.lower() in VALID_EXT]
        return rows
    
    else:
        # otherwise we want orig + next N-1 in folder
        all_imgs = sorted(glob(str(Path(tube_folder) / "*.tiff")))
        all_imgs = [_remap(p) for p in all_imgs]

        # start with the original
        selected = [orig_img]
        try:
            idx0 = all_imgs.index(orig_img)
        except ValueError:
            idx0 = -1  # if original somehow missing, just grab from start

        # take the next N-1 after it
        selected += all_imgs[idx0+1 : idx0+1 + (N-1)]

        # if we still need more, sample randomly from the rest (excluding ones we already took)
        if len(selected) < N:
            candidates = [p for p in all_imgs if p not in selected]
            random.shuffle(candidates)
            selected += candidates[: (N - len(selected))]

        # final safety‐trim
        selected = selected[:N]

        # build rows
        rows = []
        for img_path in selected:
            if Path(img_path).suffix.lower() in VALID_EXT:
                rows.append((img_path, cls))
        return rows


def main(base_dir: str, out_csv: str, workers: int, include_folders: str | None,
         old_base: str = "", new_base: str = ""):
    global OLD_BASE, NEW_BASE
    OLD_BASE, NEW_BASE = old_base, new_base
    base = Path(base_dir)
    include_set = set(include_folders.split(",")) if include_folders else None
    if include_set:
        logging.info(f"Filtering to experiments: {include_set}")

    # 1. Collect tube-level folders, their class, and first raw path
    tube_items = {}
    for csv_file in base.rglob("location_and_class.csv"):
        exp_name = csv_file.parent.name
        if include_set and exp_name not in include_set:
            continue
        with open(csv_file) as fh:
            for raw_path, cls in csv.reader(fh):
                full = _remap(raw_path)
                tube_folder = str(Path(full).parent)
                # record class and first seen raw image
                if tube_folder not in tube_items:
                    tube_items[tube_folder] = (int(cls), full)

    logging.info(f"Collected {len(tube_items)} tube-level folders to process")

    # prepare args for workers
    items = [(f, c, img) for f, (c, img) in tube_items.items()]
    n_workers = workers or int(__import__('os').getenv("SLURM_CPUS_PER_TASK", cpu_count()))
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    logging.info(f"Spawning {n_workers} workers to build {out_csv}")

    # 2. Parallel processing and writing
    with open(out_csv, "w", newline="") as fh, ThreadPool(n_workers) as pool:
        writer = csv.writer(fh)
        for idx, rows in enumerate(pool.imap_unordered(_process_tube, items, chunksize=8), start=1):
            writer.writerows(rows)
            if idx % 20 == 0 or idx == len(items):
                logging.info(f"Processed {idx}/{len(items)} tubes")

    logging.info(f"Manifest generation complete: {out_csv}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", default=DEFAULT_BASE_DIR)
    parser.add_argument("--out_csv",  default="data/manifest.csv")
    parser.add_argument("--workers", type=int, default=0,
                        help="Number of parallel workers (0 → all CPUs)")
    parser.add_argument("--include_folders", type=str, default=None,
                        help="Comma-separated list of experiment subfolder names to include")
    parser.add_argument("--old_base", default="", help="Path prefix stored in the CSVs (optional)")
    parser.add_argument("--new_base", default="", help="Replacement for --old_base (optional)")
    args = parser.parse_args()
    main(args.base_dir, args.out_csv, args.workers, args.include_folders,
         args.old_base, args.new_base)
