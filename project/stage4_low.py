"""Projection replications and a separate sub-center ArcFace control."""

import argparse
import statistics
import time
from pathlib import Path

import torch

import stage3 as s
from src.stage3_eval import csvrows


def plans(seed):
    configs = {}
    if seed != 42:
        for n in ("Projection", "Projection-Sibling"):
            configs[n] = s.settings(n, seed)
    arc = s.read(Path("configs/stage4/S4-ArcFace.json"))
    if arc != {"fine_head": "arc", "centers": 2, "scale": 32, "angle": 0.1}:
        raise ValueError("ArcFace settings")
    configs["ArcFace"] = dict(s.settings("Cosine", seed), **arc)
    return configs


def summarize(root):
    rows = []
    for seed in (42, 43, 44):
        for name in (
            "Linear",
            "Cosine",
            "Sibling",
            "Projection",
            "Projection-Sibling",
            "ArcFace",
        ):
            d = Path(f"runs32/Stage3_{seed}") / ("S3-" + name)
            if not d.exists():
                d = root / str(seed) / ("S4-" + name)
            for r in s.read(d / "results.json"):
                rows.append(dict(folder=str(d), **r))
    csvrows(root / "all.csv", rows, list(dict.fromkeys(k for r in rows for k in r)))
    means = []
    for n in dict.fromkeys(r["experiment"] for r in rows):
        for mode in ("raw", "fixed", "grid"):
            a = [r for r in rows if r["experiment"] == n and r["mode"] == mode]
            assert len(a) == 3
            m = {
                k: statistics.mean(r[k] for r in a)
                for k in a[0]
                if all(
                    isinstance(r.get(k), (int, float)) and not isinstance(r[k], bool)
                    for r in a
                )
            }
            m.pop("seed")
            means.append(
                dict(
                    model=n,
                    mode=mode,
                    sd=statistics.stdev(r["fine_accuracy"] for r in a),
                    **m,
                )
            )
    csvrows(root / "means.csv", means, list(dict.fromkeys(k for r in means for k in r)))
    s.dump(root / "means.json", means)


def main(root):
    if Path("runs32/Stage4_Low/timing.json").exists():
        raise FileExistsError("P0 completed. Use stage4.py verify instead.")
    start = time.perf_counter()
    if root.exists():
        raise FileExistsError(root)
    torch.set_num_threads(4)
    ctx = s.prepare()
    root.mkdir(parents=True)
    for seed in (42, 43, 44):
        prior = Path(f"runs32/Stage3_{seed}")
        controls = {}
        for name in ("Linear", "Cosine", "Sibling"):
            folder = prior / ("S3-" + name)
            _, cfg, _ = s.restore(ctx, folder)
            s.require(cfg == s.settings(name, seed), "historical config mismatch")
            controls[name] = folder
        cfgs = plans(seed)
        for n in list(cfgs):
            folder = prior / ("S3-" + n)
            if folder.exists():
                _, cfg, _ = s.restore(ctx, folder)
                s.require(cfg == cfgs[n], "existing result mismatch")
                del cfgs[n]
                controls[n] = folder
        if cfgs:
            s.train_all(ctx, root / str(seed), cfgs, controls)
    summarize(root)
    s.dump(
        root / "timing.json", dict(total_s=time.perf_counter() - start, **ctx["prov"])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    main(parser.parse_args().out)
