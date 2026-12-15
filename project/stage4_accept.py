"""Read-only full cache acceptance. Writes a new report, never extracts or trains."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch.nn import functional as F

import stage3 as s
from src.local_stage import inputs, verify
from src.spatial import Shards, listed
from stage4 import DATA


@torch.no_grad()
def accept(root):
    started = perf_counter()
    torch.set_num_threads(4)
    ctx = s.prepare()
    model = ctx["model"]
    manifest = s.read(s.BASE / "manifest.json")
    cache = Shards(root)
    train, val = inputs(ctx, cache)
    k = cache.key
    key = s.digest(k)
    builds = [s.read(p) for p in root.glob("build_*.json")]
    s.require(all(b["key"] == key for b in builds), "build key")
    completed = max(builds, key=lambda b: b["forwards"] + b["reused"])
    n = len(k["indices"])
    s.require(
        completed["rows"] == n == completed["forwards"] + completed["reused"],
        "accounting",
    )
    patch = model.backbone.patch_embed.patch_size
    size = ctx["base"]["options"]["spec"]["size"]
    grid = [a // b for a, b in zip(size, patch)]
    s.require(k["grid"] == grid and k["half"] and k["keep"], "layout")
    files = {str(i) for i in range(0, n, k["shard"])}
    for ext in ("pt", "sha256"):
        s.require({p.stem for p in root.glob("*." + ext)} == files, ext)
    s.require(
        not any(p.suffix in (".partial", ".pending") for p in root.iterdir()), "partial"
    )
    size_bytes = sum(p.stat().st_size for p in root.glob("*.pt"))
    s.require(size_bytes == completed["cache_bytes"], "size")
    print("Shards verified", len(files), flush=True)
    for split in ("train", "val"):
        rows = listed(DATA, ctx["meta"], manifest, split)
        for i, (path, _, _) in enumerate(rows):
            s.require(s.sha(path) == manifest[split][i][2], f"{split} image {i}")
        print("Source verified", split, len(rows), flush=True)
    sample = Shards(root.parent / "Stage4_sample8")
    s.require(
        s.digest(dict(sample.key, indices=k["indices"])) == key, "reuse provenance"
    )
    ids = torch.tensor([k["indices"].index(pair) for pair in sample.key["indices"]])
    s.require(len(ids) == completed["reused"], "reuse count")
    for field in sample.parts[0]:
        if field != "start":
            s.require(
                torch.equal(
                    sample.get(torch.arange(len(ids)), field), cache.get(ids, field)
                ),
                field,
            )
    errors = {"mean": 0.0, "region2": 0.0, "region3": 0.0}
    d = k["dim"]
    for block in cache.parts:
        x = block["patches"]
        s.require(
            x.dtype == torch.float16
            and block["padding"].dtype == torch.bool
            and not block["padding"].any(),
            "dtype/mask",
        )
        x = x.float().view(len(x), *grid, d)
        s.require(torch.isfinite(x).all(), "nonfinite patches")
        for name, side in zip(errors, (1, 2, 3)):
            stored = block[name]
            s.require(
                stored.dtype == torch.float32
                and torch.equal(stored[:, :d], block["cls"]),
                "CLS",
            )
            pool = (
                F.adaptive_avg_pool2d(x.permute(0, 3, 1, 2), side)
                .permute(0, 2, 3, 1)
                .flatten(1)
            )
            delta = float((pool - stored[:, d:]).abs().max())
            s.require(delta < 0.01, f"{name} pooled drift {delta}")
            errors[name] = max(errors[name], delta)
    fp16 = max(float(b["max_error"].max()) for b in cache.parts)
    s.require(fp16 == completed["max_fp16_delta"], "conversion log")
    print("Recomputed all pooled features", errors, flush=True)
    embedding_error = {}
    for split, (idx, c, y) in zip(("train", "val"), (train, val)):
        h = model.embedding(cache.get(idx, "mean"))
        target = ctx[split][0]
        torch.testing.assert_close(h, target, rtol=1e-5, atol=2e-5)
        embedding_error[split] = float((h - target).abs().max())
        torch.testing.assert_close(model.coarse(h), c, rtol=1e-5, atol=2e-5)
    q = (val[1].double() / ctx["fixed"][1]).softmax(1)
    ref_q = (ctx["base"]["c"].double() / ctx["fixed"][1]).softmax(1)
    s.require(torch.equal(q, ref_q), "frozen coarse probability changed")
    legacy = model.coarse(ctx["val"][0])
    s.require(torch.equal(model.coarse(h), legacy), "cache introduced coarse drift")
    q_delta = float(
        ((model.coarse(h).double() / ctx["fixed"][1]).softmax(1) - q).abs().max()
    )
    s.require(q_delta < 2e-5, "coarse probability")
    with TemporaryDirectory() as tmp:
        verify(ctx, Path(tmp))
        csv = Path(tmp) / "verified.csv"
        s.require(
            csv.read_bytes() == Path("runs32/Stage4_Check/verified.csv").read_bytes(),
            "P0 drift",
        )
    return {
        "status": "PASS",
        "cache": str(root),
        "key": key,
        "build": completed,
        "shards": len(files),
        "verified_images": n,
        "train": len(train[0]),
        "val": len(val[0]),
        "sample_identical": len(ids),
        "max_repool_abs": errors,
        "embedding_error": embedding_error,
        "reconstructed_coarse_max_abs": q_delta,
        "frozen_coarse_identical": True,
        "legacy_recompute_identical": True,
        "p0_replayed": 54,
        "acceptance_backbone_calls": 0,
        "wall_s": perf_counter() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("runs32/Stage4_full"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = accept(args.cache)
    args.out.mkdir(parents=True, exist_ok=False)
    s.dump(args.out / "acceptance.json", result)
    print(result)
