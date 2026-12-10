import torch, hashlib
from torch.utils.data import Dataset
from pathlib import Path

class VialDataset(Dataset):
    def __init__(self, csv_file, mode, target_size=(1920,1200),
                 cache_dir="data/cache"):
        self.items = [l.strip().split(",") for l in open(csv_file) if l.strip()]
        self.cache = Path(cache_dir)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, cls = self.items[idx]
        # same md5 key that cache_masks.py wrote
        key_file = hashlib.md5(path.encode()).hexdigest() + ".pt"
        tensor_path = self.cache / key_file

        if not tensor_path.exists():
            raise FileNotFoundError(f"Cache not found for {path!r}: looked for {tensor_path}")
        img_t, mask_t = torch.load(tensor_path)
        return (img_t, mask_t), int(cls)



