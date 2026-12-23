"""Run from the project directory. Full cache and fitting require explicit options."""

import argparse
from pathlib import Path

import torch

import stage3 as s
from src.spatial import build_cache

DATA = Path("../GroceryStoreDataset-master/dataset")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=["sample", "full", "fit", "experts", "audit", "verify", "test"]
    )
    p.add_argument("--cache", type=Path, default=Path("runs32/Stage4_sample8"))
    p.add_argument("--out", type=Path)
    p.add_argument("--variant", default="Mean")
    p.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    p.add_argument("--base", type=Path)
    p.add_argument("--reuse", type=Path)
    p.add_argument("--f42-run", type=Path, help="Use the coarse path from a new frozen-mean F42 run")
    p.add_argument("--expert", type=Path, help="Melon expert run to include in official test")
    p.add_argument("--epochs", type=int)
    p.add_argument("--head-lr", type=float)
    p.add_argument("--patience", type=int)
    p.add_argument("--melon-only", action="store_true")
    p.add_argument("--confirm-cost", action="store_true")
    a = p.parse_args()
    if a.epochs is not None and a.epochs < 1 or a.head_lr is not None and not 0 < a.head_lr < float("inf"):
        p.error("epochs and head learning rate must be positive")
    if a.patience is not None and (a.action != "fit" or a.patience < 0):
        p.error("nonnegative --patience is available for fit")
    if a.melon_only and a.action != "experts":
        p.error("--melon-only requires experts")
    if any(x is not None for x in (a.epochs, a.head_lr)) and a.action not in ("fit", "experts"):
        p.error("training overrides require fit or experts")
    if a.action in ("full", "fit", "experts") and not a.confirm_cost:
        p.error("explicit --confirm-cost required")
    torch.set_num_threads(4)
    if a.action == "test":
        if not all((a.out, a.base, a.f42_run)):
            p.error("test requires --out, --base and --f42-run")
        from src.local_test import official_test

        official_test(a, DATA)
        return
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
