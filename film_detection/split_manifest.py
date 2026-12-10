"""Split a manifest CSV (image_path,class) into stratified train / val / test files."""
import pandas as pd, argparse, numpy as np
from sklearn.model_selection import train_test_split

def main(manifest, out_dir,drop_errors, seed=8):
    df = pd.read_csv(manifest, header=None, names=["path","class"])
    if drop_errors:
        # Drop rows with class 2 (error)
        df = df[df["class"] != 2]
        df = df[df["class"] != 4]
        print("Removed rows with class 2 and 4 (error classes)")
    else:
        print(f"Keeping {len(df)} rows with all classes")
    train_val, test = train_test_split(df, test_size=0.2,
                                       stratify=df["class"], random_state=seed)
    train, val      = train_test_split(train_val, test_size=0.25,
                                       stratify=train_val["class"], random_state=seed)
    for name, sub in [("train",train), ("val",val), ("test",test)]:
        sub.to_csv(f"{out_dir}/{name}.csv", index=False, header=False)
        print(f"{name}: {len(sub)} rows → {out_dir}/{name}.csv")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--out_dir",  default="data")
    p.add_argument("--keep_errors", dest="drop_errors", action="store_false",
                   help="keep the error classes 2 and 4")
    main(**vars(p.parse_args()))
