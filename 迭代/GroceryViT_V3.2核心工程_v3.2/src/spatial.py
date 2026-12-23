"""One frozen forward per image. Cache raw patches separately from pooled vectors."""

import csv
import os
import shutil
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .config import digest
from .data import dump, sha
from .features import save_pt
from .views import Views


def pack(tokens, prefix, grid, half=True, keep=True, valid=None):
    if prefix < 1 or tokens.ndim != 3 or tokens.size(1) != prefix + grid[0] * grid[1]:
        raise ValueError("invalid token grid")
    cls = tokens[:, 0].float()
    x = tokens[:, prefix:].float()
    if not tokens.isfinite().all():
        raise ValueError("nonfinite")
    w = (
        torch.ones_like(x[:, :, :1])
        if valid is None
        else valid.reshape(len(x), -1, 1).float()
    )
    if (w.sum(1) == 0).any():
        raise ValueError("no valid patches")
    mean = (x * w).sum(1) / w.sum(1)
    result = {"cls": cls.clone(), "mean": torch.cat((cls, mean), 1)}

    def pool(a, k):
        return (
            F.adaptive_avg_pool2d(a.transpose(1, 2).reshape(len(x), -1, *grid), k)
            .flatten(2)
            .transpose(1, 2)
        )

    for k in (2, 3):
        regions = pool(x * w, k) / pool(w, k).clamp_min(1e-8)
        result["region" + str(k)] = torch.cat((cls, regions.flatten(1)), 1)
    if keep:
        v = x.half() if half else x.clone()
        torch.testing.assert_close(x, v.float(), rtol=6e-4, atol=1e-4)
        result.update(
            patches=v,
            padding=~w.squeeze(-1).bool(),
            max_error=(v.float() - x).abs().amax().reshape(1),
        )
    return result


def listed(root, meta, manifest, split):
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    rows = []
    with (root / (split + ".txt")).open(encoding="utf-8-sig") as f:
        for rel, y, z in csv.reader(f):
            y = meta["fine_ids"].index(int(y))
            z = meta["coarse_ids"].index(int(z))
            path = (root / rel).resolve()
            if not path.is_relative_to(root.resolve()) or meta["parents"][y] != z:
                raise ValueError("manifest")
            rows.append((str(path), y, z))
    if [list(r[1:]) for r in rows] != [r[:2] for r in manifest[split]]:
        raise ValueError("index mismatch")
    return rows


def check_shard(path):
    stamp = path.with_suffix(".sha256")
    return path.is_file() and stamp.is_file() and stamp.read_text() == sha(path)


def write_shard(path, data):
    save_pt(data, path)
    tmp = path.with_suffix(".pending")
    tmp.write_text(sha(path))
    os.replace(tmp, path.with_suffix(".sha256"))


@torch.no_grad()
def build_cache(
    ctx,
    root,
    data,
    manifest,
    small=True,
    keep=True,
    half=True,
    shard=8,
    aspect="resize",
    reuse=None,
):
    m = ctx["model"].eval()
    cfg = dict(ctx["base"]["options"], aspect=aspect)
    size = cfg["spec"]["size"]
    patch = m.backbone.patch_embed.patch_size
    if any(s % p for s, p in zip(size, patch)):
        raise ValueError("patch size")
    grid = tuple(s // p for s, p in zip(size, patch))
    paths = []
    indices = []
    for split in ("train", "val"):
        rows = listed(data, ctx["meta"], manifest, split)
        selected = range(len(rows))
        if small:
            selected = [
                next(
                    i
                    for i, r in enumerate(rows)
                    if r[1] == ctx["meta"]["fine_ids"].index(f)
                )
                for f in (11, 13, 53, 57)
            ]
        for i in selected:
            paths.append(rows[i])
            indices.append((split, i))
    key = {
        "schema": 1,
        "train_key": ctx["prov"]["train_cache"],
        "val_key": ctx["prov"]["val_cache"],
        "weight": ctx["prov"]["weight"],
        "manifest": ctx["prov"]["manifest"],
        "aspect": aspect,
        "half": half,
        "keep": keep,
        "grid": list(grid),
        "prefix": m.prefix,
        "dim": m.dim,
        "shard": shard,
        "indices": indices,
    }
    root.mkdir(parents=True, exist_ok=True)
    mark = root / "key.json"
    import json

    if mark.exists():
        if digest(json.loads(mark.read_text())) != digest(key):
            raise ValueError("cache incompatible")
    else:
        if any(root.iterdir()):
            raise ValueError("not a cache directory")
        dump(mark, key)
    d = m.dim
    estimate = len(paths) * (
        18 * d * 4 + (grid[0] * grid[1] * (d * (2 if half else 4) + 1) if keep else 0)
    )
    print("Payload estimate bytes", estimate, flush=True)
    if (
        shutil.disk_usage(root).free + sum(p.stat().st_size for p in root.glob("*.pt"))
        < estimate + 64 * 1024**2
    ):
        raise OSError("disk budget")
    ds = Views(paths, cfg)
    source = Shards(reuse) if reuse is not None else None
    reuse_ids = {}
    if source is not None:
        if digest(dict(source.key, indices=indices)) != digest(key):
            raise ValueError("incompatible sample cache")
        reuse_ids = {tuple(pair): i for i, pair in enumerate(source.key["indices"])}
    t = time.perf_counter()
    count = 0
    reused = 0
    for start in range(0, len(paths), shard):
        file = root / f"{start}.pt"
        if check_shard(file):
            continue
        parts = []
        for j in range(start, min(start + shard, len(paths))):
            split, i = indices[j]
            if sha(paths[j][0]) != manifest[split][i][2]:
                raise ValueError("image changed")
            if (split, i) in reuse_ids:
                pos = reuse_ids[split, i]
                block = source.parts[pos // shard]
                parts.append(
                    {
                        k: v[pos % shard : pos % shard + 1]
                        for k, v in block.items()
                        if k != "start"
                    }
                )
                reused += 1
                continue
            x = ds[j][0][None]
            tokens = m.backbone.forward_features(x[:, :3])
            valid = F.max_pool2d(x[:, 3:], patch) > 0 if x.size(1) == 4 else None
            part = pack(tokens, m.prefix, grid, half, keep, valid)
            count += 1
            if aspect == "resize":
                actual = m.embedding(part["mean"])
                target = ctx["train" if split == "train" else "val"][0][i : i + 1]
                torch.testing.assert_close(actual, target, atol=2e-5, rtol=1e-5)
                part["delta"] = (actual - target).abs().amax().view(1)
            parts.append(part)
        combined = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        combined["start"] = start
        write_shard(file, combined)
        print(start + len(parts), "/", len(paths), flush=True)
    elapsed = time.perf_counter() - t
    cache = Shards(root)
    stats = {
        "extract_s": elapsed,
        "forwards": count,
        "reused": reused,
        "rows": len(paths),
        "cache_bytes": sum(p.stat().st_size for p in root.glob("*.pt")),
        "max_fp16_delta": max(float(a["max_error"].max()) for a in cache.parts)
        if keep
        else None,
        "max_embedding_delta": max(float(a["delta"].max()) for a in cache.parts)
        if aspect == "resize"
        else None,
        "estimated_payload": estimate,
        "key": digest(key),
    }
    dump(root / ("build_" + str(time.time_ns()) + ".json"), stats)
    return stats


class Shards:
    def __init__(self, root):
        import json

        self.root = Path(root)
        self.key = json.loads((self.root / "key.json").read_text())
        self.shard = self.key["shard"]
        self.parts = []
        for start in range(0, len(self.key["indices"]), self.shard):
            p = self.root / f"{start}.pt"
            if not check_shard(p):
                raise ValueError("incomplete or corrupt shard " + str(p))
            item = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
            n = min(self.shard, len(self.key["indices"]) - start)
            d = self.key["dim"]
            if item["start"] != start or any(
                item[k].shape != (n, d * width)
                for k, width in [
                    ("cls", 1),
                    ("mean", 2),
                    ("region2", 5),
                    ("region3", 10),
                ]
            ):
                raise ValueError("bad shape")
            if self.key["keep"]:
                a, b = self.key["grid"]
                if item["patches"].shape != (n, a * b, d) or item["padding"].shape != (
                    n,
                    a * b,
                ):
                    raise ValueError("bad token shape")
            self.parts.append(item)

    def get(self, idx, key):
        if idx.min() < 0 or idx.max() >= len(self.key["indices"]):
            raise IndexError("index")
        return torch.stack(
            [self.parts[i // self.shard][key][i % self.shard] for i in idx.tolist()]
        )
