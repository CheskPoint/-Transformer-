"""Offline verification of P4 end states and portable P5 handoff index."""
import argparse
from pathlib import Path

import torch

from src.formal import read
from src.io_utils import sha256_file, write_csv


def check(root, out):
    assert __debug__
    torch.set_num_threads(8)
    plan = read(root/"plan.json")
    inventory = []
    for name in plan["config"]["full"]["models"]:
        for seed in plan["config"]["seeds"]:
            folder = root/name/str(seed)
            done = read(folder/"complete.json")
            weights = torch.load(folder/"weights.pt", weights_only=True, map_location="cpu")
            for kind, number in (("last",20), ("best",done["best_epoch"])):
                payload = torch.load(folder/(kind+".pt"), weights_only=True, map_location="cpu")
                assert payload["identity"] == done["identity"]
                p = payload["progress"]
                assert p["epoch"] == number and p["best_epoch"] == done["best_epoch"]
                assert p["checks"]["steps"] == 165*number
                assert all(s["step"].item() == 165*number for s in payload["optimizer"]["state"].values())
                if kind == "best":
                    assert weights.keys() == payload["model"].keys()
                    assert all(torch.equal(t,payload["model"][k]) for k,t in weights.items())
                if name in ("M4","M5"):
                    active = read(folder/"initial.json")["trainable"]
                    assert all(p["checks"]["updated_max_abs"]["backbone."+k] > 0 for k in active)
                del payload
            row = dict(model=name, seed=seed, best_epoch=number, directory=folder.as_posix(),
                       fine_logits="0:81", coarse_logits="81:124" if name in ("M3","M4") else "parent_sum",
                       validation_sha256=plan["samples"]["val"], labels_sha256=plan["labels"])
            for f in ("best.pt","weights.pt","predictions.csv"):
                row[f+"_sha256"] = sha256_file(folder/f)
                assert row[f+"_sha256"] == done["hashes"][f]
            inventory.append(row)
            print(name,seed,"best",number,"last 20 steps 3300 verified")
    write_csv(out/"validation_index.csv", inventory[0].keys(), inventory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check(args.run,args.output)
