"""Compare CPU settings on the same 16 real training images, excluding decoding."""
import json
from pathlib import Path
from time import perf_counter

import torch

from src.dataset import GroceryDataset, make_loader
from src.models import GroceryClassifier
from src.transforms import PreprocessSpec, build_transform


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    ds = GroceryDataset(Path("../GroceryStoreDataset-master/dataset"), Path("results/audit/official-v2"),
                        "train", build_transform(PreprocessSpec()))
    batch = next(iter(make_loader(ds, batch_size=16, seed=42, shuffle=True)))
    print(json.dumps(batch["sample_id"]))
    for name in ["M1", "M2"]:
        model = GroceryClassifier(name, ds.labels, Path("data/weights"), 42).eval()
        for threads in [2, 4, 8]:
            torch.set_num_threads(threads)
            for size in [8, 16]:
                chunks = batch["image"].split(size)
                times = []
                for _ in range(4):
                    start = perf_counter()
                    for x in chunks:
                        model.extract_features(x)
                    times.append(perf_counter() - start)
                print(json.dumps(dict(model=name, threads=threads, batch=size,
                                      warmup_s=times[0], seconds_per_16=times[1:])))


if __name__ == "__main__":
    main()
