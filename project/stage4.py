"""Run from the project directory. Full cache and fitting require explicit options."""

import argparse
from pathlib import Path

import torch

import stage3 as s
from src.spatial import build_cache

DATA = Path("../shared/archive/GroceryStoreDataset-master/dataset")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=["sample", "full", "fit", "experts", "audit", "verify"]
    )
    p.add_argument("--cache", type=Path, default=Path("runs32/Stage4_sample8"))
    p.add_argument("--out", type=Path)
    p.add_argument("--variant", default="Mean")
    p.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    p.add_argument("--base", type=Path)
    p.add_argument("--reuse", type=Path)
    p.add_argument("--confirm-cost", action="store_true")
    a = p.parse_args()
    if a.action in ("full", "fit", "experts") and not a.confirm_cost:
        p.error("explicit --confirm-cost required")
    torch.set_num_threads(4)
    ctx = s.prepare()
    manifest = s.read(s.BASE / "manifest.json")
    if a.action in ("sample", "full"):
        print(
            build_cache(
                ctx, a.cache, DATA, manifest, small=a.action == "sample", reuse=a.reuse
            )
        )
        try:
            import psutil

            print("Peak working set", psutil.Process().memory_info().peak_wset)
        except (ImportError, AttributeError):
            pass
        return
    if not a.out:
        p.error("--out required")
    from src.local_stage import run

    run(ctx, a, DATA, manifest)


if __name__ == "__main__":
    main()
