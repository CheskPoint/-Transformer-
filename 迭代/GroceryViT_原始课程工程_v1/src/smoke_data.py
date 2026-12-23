"""P3 only. Preserve the exact shuffled row order in both execution paths."""
from collections import defaultdict
import random
from time import perf_counter

import torch

from .dataset import GroceryDataset, make_loader
from .feature_cache import cache_key, load_features, save_features
from .io_utils import sha256_file, write_csv, write_json
from .transforms import PreprocessSpec, build_transform


def subsets(root, audit, out, cfg):
    datasets, coverage = {}, {}
    for split in ("train", "val"):
        ds = GroceryDataset(root, audit, split, build_transform(PreprocessSpec()))
        groups = defaultdict(list)
        for row in ds.records:
            groups[int(row["fine_idx"])].append(row)
        rng = random.Random(cfg["seed"])
        k = cfg["per_class"][split]
        ds.records = [r for i in sorted(groups) for r in rng.sample(groups[i], min(k, len(groups[i])))]
        rng.shuffle(ds.records)
        for row in ds.records:
            assert row["relative_path"].startswith(split + "/")
            assert ds.labels["fine_to_coarse"][int(row["fine_idx"])] == int(row["coarse_idx"])
        coverage[split] = {"n": len(ds)}
        for level in ("fine", "coarse"):
            seen = {int(r[level + "_id"]) for r in ds.records}
            all_ids = {r[level + "_id"] for r in ds.labels[level + "_classes"]}
            coverage[split][level] = dict(count=len(seen), missing_ids=sorted(all_ids - seen))
        write_csv(out / (split + ".csv"), ds.records[0].keys(), ds.records)
        datasets[split] = ds
    write_json(out / "coverage.json", coverage)
    return datasets


def loader(ds, cfg):
    return make_loader(ds, batch_size=cfg["batch_size"], seed=cfg["seed"], workers=cfg["workers"])


@torch.no_grad()
def frozen_data(model, datasets, out, cfg, *, show_progress=False):
    model.eval()
    result, stats = {}, {}
    folder = out / "cache"
    for split, ds in datasets.items():
        key = cache_key(model, ds.audit, split, torch.device("cpu"),
                        subset_sha256=sha256_file(out / (split + ".csv")))
        info = stats[split] = dict(metadata=key.metadata(), file=key.filename())
        if model.model_id != "M3" and not (folder / key.filename()).exists():
            features, ids, fine, coarse = [], [], [], []
            start = perf_counter()
            if show_progress:
                print(f"{model.model_id} {split} feature extraction: 0/{len(ds)} images", flush=True)
            for batch_number, b in enumerate(loader(ds, cfg), 1):
                features.append(model.extract_features(b["image"]))
                ids.extend(b["sample_id"])
                fine.append(b["fine_idx"])
                coarse.append(b["coarse_idx"])
                if show_progress and (batch_number == 1 or batch_number % 16 == 0 or len(ids) == len(ds)):
                    print(f"{model.model_id} {split} feature extraction: {len(ids)}/{len(ds)} images", flush=True)
            info["extract_s"] = perf_counter() - start
            start = perf_counter()
            save_features(folder, key, ds.records, torch.cat(features), ids, torch.cat(fine), torch.cat(coarse))
            info["write_s"] = perf_counter() - start
        start = perf_counter()
        data = load_features(folder, key, ds.records)
        result[split] = [dict(features=x, fine_idx=f, coarse_idx=c, sample_id=i)
                         for x, f, c, i in zip(data["features"], data["fine"], data["coarse"], data["sample_ids"])]
        info.update(load_s=perf_counter() - start, bytes=(folder / key.filename()).stat().st_size)
    return result, stats
