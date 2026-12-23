import argparse
import gc
import json
import math
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch
import yaml

from src.checkpoint import restore_checkpoint
from src.dataset import GroceryDataset
from src.formal import publish, read, train
from src.io_utils import sha256_file, write_csv
from src.models import MODEL_IDS
from src.smoke_train import epoch
from src.smoke_verify import evaluate
from src.sources import WEIGHTS
from src.transforms import PreprocessSpec, build_transform


def run(root, data_root, smoke=False, *, epochs=None, head_lr=None, seeds=None, test=False):
    assert __debug__
    cfg = yaml.safe_load(Path("configs/p4.yaml").read_text())
    assert cfg["full"]["models"] == list(MODEL_IDS) and cfg["seeds"] == [42,43,44] and cfg["epochs"] == 20
    if smoke:
        cfg.update(epochs=2, seeds=[42], status="integration")
    else:
        overrides = dict(epochs=epochs, head_lr=head_lr, seeds=seeds)
        cfg.update({key: value for key, value in overrides.items() if value is not None})
        cfg["full"]["seeds"] = cfg["seeds"]
    torch.set_num_threads(cfg["threads"])
    root.mkdir(exist_ok=True, parents=True)
    data = {}
    hashes = {}
    for split, n in (("train", 2640), ("val", 296)):
        ds = GroceryDataset(data_root, Path("results/audit/official-v2"), split, build_transform(PreprocessSpec()))
        assert len(ds) == n
        if smoke:
            ds.records = ds.records[::max(1,n//18)][:18]
        data[split] = ds
        path = root/(split+".csv")
        write_csv(path, ds.records[0].keys(), ds.records)
        hashes[split] = sha256_file(path)
    plan = dict(config=cfg, samples=hashes, labels=ds.audit["labels_sha256"],
                pretrained={k:v.sha256 for k,v in WEIGHTS.items()}, torch=str(torch.__version__))
    if (root/"plan.json").exists():
        assert read(root/"plan.json") == plan
    else:
        publish(root/"plan.json", plan)
    def event(*args):
        msg = " ".join(map(str, (datetime.now().isoformat(), *args)))
        print(msg, flush=True)
        with (root/"events.log").open("a", encoding="utf8") as f:
            print(msg, file=f)
    event("start", subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip())
    for name in MODEL_IDS:
        for seed in cfg["seeds"]:
            identity = dict(plan, model=name, config=dict(cfg, seed=seed))
            for attempt in range(3):
                try:
                    event("begin", name, seed, attempt+1)
                    if smoke and attempt == 0:
                        train(root, data, identity, stop_after=1)
                    train(root, data, identity)
                    if smoke:
                        train(root, data, identity)
                    event("done", name, seed)
                    break
                except Exception:
                    event("failed", name, seed, traceback.format_exc())
                    if attempt == 2:
                        raise
                    gc.collect()
                    time.sleep(3)
    if test:
        test_data = GroceryDataset(data_root, Path("results/audit/official-v2"), "test", build_transform(PreprocessSpec()))
        assert len(test_data) == 2485
        for name in MODEL_IDS:
            for seed in cfg["seeds"]:
                directory = root / name / str(seed)
                dest = directory / "test"
                if (dest / "run.json").exists():
                    continue
                identity = dict(plan, model=name, config=dict(cfg, seed=seed))
                model, saved = restore_checkpoint(directory / "best.pt", test_data.labels,
                                                  expected_identity=identity, device=torch.device("cpu"))
                stats, _, ids, output = epoch(model, test_data, test_data.labels, identity["config"])
                assert ids == [row["sample_id"] for row in test_data.records]
                dest.mkdir(exist_ok=True)
                evaluate(dest, test_data, output)
                publish(dest / "run.json", dict(best_epoch=saved["progress"]["epoch"],
                                                parameters=model.parameter_counts(), stats=stats))
    event("all complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../GroceryStoreDataset-master/dataset"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--head-lr", type=float)
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], action="append")
    parser.add_argument("--test", action="store_true", help="Evaluate saved best models on official test after training")
    args = parser.parse_args()
    if args.smoke and (args.test or any(value is not None for value in (args.epochs, args.head_lr, args.seed))):
        parser.error("--smoke uses its own settings")
    if args.epochs is not None and args.epochs < 1:
        parser.error("epochs must be positive")
    if args.head_lr is not None and (not math.isfinite(args.head_lr) or args.head_lr <= 0):
        parser.error("head learning rate must be positive and finite")
    run(args.output_dir, args.data_root, args.smoke, epochs=args.epochs, head_lr=args.head_lr,
        seeds=args.seed, test=args.test)
