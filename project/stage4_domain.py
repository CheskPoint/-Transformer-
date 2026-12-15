"""Validate an independent collection without loading official evaluation data."""

import argparse
import csv
from pathlib import Path

from PIL import Image

from src.data import sha
from stage2 import BASE, read


def domain_rows(file, meta, manifest):
    known = {r[2] for split in ("train", "val") for r in manifest[split]}
    seen = set()
    assigned = {}
    partitions = {
        k: []
        for k in (
            "extra_train",
            "calibration",
            "extra_val",
            "extra_test",
            "unknown_val",
            "unknown_test",
        )
    }
    with file.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            split = r["split"].strip()
            path = (file.parent / r["path"]).resolve()
            if split not in partitions or not r["source"].strip():
                raise ValueError("split/source")
            if (
                "web_v1" in (str(path) + " " + r["source"]).lower()
                or "GroceryStoreDataset-master".lower() in str(path).lower()
            ):
                raise ValueError("independent data required")
            for field in ("entity", "batch"):
                group = r[field].strip().casefold()
                if not group or assigned.setdefault((field, group), split) != split:
                    raise ValueError("missing or leaking " + field)
            if split.startswith("unknown_"):
                if r["fine_id"].strip() or not r["true_label"].strip():
                    raise ValueError("unknown label")
                y = z = -1
            else:
                y = meta["fine_ids"].index(int(r["fine_id"]))
                z = meta["parents"][y]
            fingerprint = sha(path)
            if fingerprint in seen or fingerprint in known:
                raise ValueError("duplicate image")
            with Image.open(path) as im:
                im.verify()
            seen.add(fingerprint)
            partitions[split].append((str(path), y, z))
    if not seen:
        raise ValueError("empty collection")
    return partitions


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    rows = domain_rows(
        p.parse_args().csv, read(BASE / "labels.json"), read(BASE / "manifest.json")
    )
    print({k: len(v) for k, v in rows.items()})
