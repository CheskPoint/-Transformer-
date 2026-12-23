"""One smoke epoch plus an isolated next-step recovery check. No test or formal mode."""
import argparse
import copy
import random
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
import yaml

from src.io_utils import sha256_file, write_csv, write_json
from src.models import GroceryClassifier, MODEL_IDS
from src.transforms import PreprocessSpec
from src.smoke_data import frozen_data, subsets
from src.smoke_train import check_parameters, epoch, optimizer
from src.smoke_verify import evaluate, verify_resume


def run_epoch(model, labels, datasets, out, cfg, initial):
    opt = optimizer(model, cfg)
    stats, outputs = {}, {}
    for split, ds in datasets.items():
        stats[split], rows, ids, outputs[split] = epoch(model, ds, labels, cfg, opt if split == "train" else None)
        records = ds.records if hasattr(ds, "records") else ds
        assert ids == [r["sample_id"] for r in records]
        write_csv(out / (split + "_batches.csv"), rows[0].keys(), rows)
    stats["parameters"] = check_parameters(model, initial, opt, stats["train"]["batches"])
    entry = {"epoch": 1, **{s+"_"+k: v for s in datasets for k, v in stats[s].items()}}
    write_csv(out / "epoch_log.csv", entry.keys(), [entry])
    print(out, entry, flush=True)
    return opt, stats, outputs


def main():
    if not __debug__:
        raise RuntimeError("P3 requires assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/p3_smoke.yaml"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../GroceryStoreDataset-master/dataset"))
    args = parser.parse_args()
    start = perf_counter()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    assert (cfg["stage"], cfg["device"], cfg["epochs"], cfg["optimizer"], cfg["scheduler"]) == (
        "P3_smoke", "cpu", 1, "AdamW", None)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(cfg["threads"])
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    data = subsets(args.data_root, Path("results/audit/official-v2"), out, cfg)
    labels = data["train"].labels
    identity = dict(config=cfg, git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    labels=data["train"].audit["labels_sha256"],
                    manifests={s: sha256_file(out / (s+".csv")) for s in data})
    write_json(out / "identity.json", identity)
    summary = {}
    for name in MODEL_IDS[:4]:
        folder = out / name / str(cfg["seed"])
        folder.mkdir(parents=True)
        model = GroceryClassifier(name, labels, Path("data/weights"), cfg["seed"],
                                  unfreeze_blocks=cfg["unfreeze_blocks"])
        assert model.preprocess == PreprocessSpec()
        initial = copy.deepcopy(model.state_dict())
        info = summary[name] = dict(counts=model.parameter_counts())
        write_json(folder / "config.json", dict(identity, model=name, preprocess=model.preprocess.as_dict()))
        if name != "M4":
            cache, info["cache"] = frozen_data(model, data, out, cfg)
            cached = folder / "cached"
            cached.mkdir()
            _, info["cached"], base = run_epoch(model, labels, cache, cached, cfg, initial)
            model.load_state_dict(initial)
        opt, info["online"], outputs = run_epoch(model, labels, data, folder, cfg, initial)
        info["shapes"] = {s: [list(x.shape) for x in outputs[s]] for s in data}
        if name != "M4":
            for split in data:
                torch.testing.assert_close(base[split], outputs[split], atol=1e-5, rtol=1e-5)
            info["max_cache_logit_delta"] = {s: (outputs[s][-1]-base[s][-1]).abs().max().item() for s in data}
        if name == "M2":
            fine = {s: outputs[s][2] for s in data}
        if name == "M3":
            for s in data:
                assert info["cache"][s]["file"] == summary["M2"]["cache"][s]["file"]
                torch.testing.assert_close(fine[s], outputs[s][2], atol=0, rtol=0)
            info["fine_equal_M2"] = True
        rows = evaluate(folder, data["val"], outputs["val"])
        verify_resume(folder, model, opt, dict(identity, model=name), data["train"], data["val"],
                      info["online"], outputs["val"], rows)
        info["process_peak_wset_to_date"] = psutil.Process().memory_info().peak_wset
        write_json(out / "summary.json", summary)
        print(name, "verified", flush=True)
    write_json(out / "complete.json", dict(elapsed_s=perf_counter()-start,
               peak_wset=psutil.Process().memory_info().peak_wset, models=list(summary)))


if __name__ == "__main__":
    main()
