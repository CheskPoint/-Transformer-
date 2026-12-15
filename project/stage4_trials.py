"""Sequential local trials on the accepted immutable F42 cache."""

import argparse
from pathlib import Path
from threading import Event, Thread
from time import perf_counter as now
from types import SimpleNamespace

import psutil
import torch

import stage3 as s
from src.local_stage import CONFIG, inputs, run
from src.spatial import Shards

CACHE = Path("runs32/Stage4_full")
ROOT = Path("runs32/Stage4_Formal")
POOLS = ["Mean", "Region2", "Region3", "SingleAttention", "MultiQuery4"]


class Meter(Shards):
    def reset(self):
        self.seconds = 0.0
        self.bytes = 0

    def get(self, idx, key):
        t = now()
        value = super().get(idx, key)
        self.seconds += now() - t
        self.bytes += value.numel() * value.element_size()
        return value


def trial(ctx, seed, name, base):
    root = ROOT / str(seed)
    dest = root / name
    if dest.exists():
        s.require((dest / "resources.json").exists(), "incomplete: " + str(dest))
        print("skip", dest)
        return
    exp = name.startswith("Experts-")
    a = SimpleNamespace(
        action="experts" if exp else "fit",
        seed=seed,
        variant=name,
        cache=CACHE,
        out=dest,
        base=root / base if base else None,
    )
    cache = ctx["shared_cache"]
    cache.reset()
    proc = psutil.Process()
    stop = Event()
    rss = [proc.memory_info().rss]

    def sample():
        while not stop.wait(0.15):
            rss.append(proc.memory_info().rss)

    thread = Thread(target=sample, daemon=True)
    print("Start", dest, flush=True)
    t = now()
    thread.start()
    try:
        run(ctx, a, None, None)
    finally:
        stop.set()
        thread.join()
    elapsed = now() - t
    rss.append(proc.memory_info().rss)
    usage = {
        "elapsed_s": elapsed,
        "read_s": cache.seconds,
        "logical_bytes": cache.bytes,
        "peak_rss_sampled": max(rss),
        "peak_process": proc.memory_info().peak_wset,
        "cache_key": s.digest(cache.key),
        "base": base,
        "backbone_calls": 0,
    }
    for folder in (
        sorted(p.parent for p in dest.glob("*/results.json")) if exp else [dest]
    ):
        for r in s.read(folder / "results.json"):
            pred = s.load(folder / r["mode"] / "predictions.pt")
            ref = s.load(
                Path(f"runs32/Stage3_{seed}/S3-Linear") / r["mode"] / "predictions.pt"
            )
            torch.testing.assert_close(pred["q"], ref["q"], atol=1e-10, rtol=1e-10)
            s.require(torch.equal(pred["y"], ctx["val"][2]), "val order")
            if r["mode"] == "grid":
                print(
                    folder.name,
                    round(r["fine_accuracy"], 5),
                    r["sibling_errors"],
                    round(r["fine_nll"], 4),
                    flush=True,
                )
    s.dump(dest / "resources.json", usage)
    print(usage, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    args = p.parse_args()
    torch.set_num_threads(4)
    t = now()
    ctx = s.prepare()
    mid = now()
    cache = Meter(CACHE)
    inputs(ctx, cache)
    s.require(
        s.digest(cache.key)
        == s.read(Path("runs32/Stage4_Acceptance/strict/acceptance.json"))["key"],
        "cache",
    )
    ctx["shared_cache"] = cache

    def forbidden(*args, **kwargs):
        raise RuntimeError("No backbone forwards")

    ctx["model"].backbone.forward_features = forbidden
    ROOT.mkdir(exist_ok=True)
    import time

    s.dump(
        ROOT / f"session_{time.time_ns()}.json",
        {
            "seed": args.seed,
            "models": args.names,
            "prepare_s": mid - t,
            "cache_check_s": now() - mid,
        },
    )
    for name in args.names:
        if name.startswith("Experts-"):
            base = name.removeprefix("Experts-")
        elif name.endswith("-Sibling"):
            base = name.removesuffix("-Sibling")
            orig = s.read(CONFIG / f"S4-{base}.json")
            cfg = dict(orig, sibling=0.25)
            file = CONFIG / f"S4-{name}.json"
            if not file.exists():
                s.dump(file, cfg)
            s.require(s.read(file) == cfg, "Sibling contrast")
        else:
            s.require(name in POOLS, "pool")
            base = None if name == "Mean" else "Mean"
            orig = s.read(CONFIG / "S4-Mean.json")
            spec = s.read(CONFIG / f"S4-{name}.json")
            s.require(spec == dict(orig, local_pool=spec["local_pool"]), "budget")
        trial(ctx, args.seed, name, base)


if __name__ == "__main__":
    main()
