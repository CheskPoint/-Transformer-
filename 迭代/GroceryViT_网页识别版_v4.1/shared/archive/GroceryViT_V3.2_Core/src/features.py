import os

import PIL
import timm
import torch
import torchvision
from torch.utils.data import Dataset

from .config import digest


def backbone_hash(model):
    import hashlib

    h = hashlib.sha256()
    for name, t in model.backbone.state_dict().items():
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def cache_key(model, cfg, manifest):
    return digest(
        [
            [
                32,
                torchvision.__version__.split("+")[0],
                PIL.__version__,
                cfg["aspect"],
                cfg["crop"],
                cfg["augment"],
                "forward_features",
                cfg["views"],
                cfg["seed"],
                cfg["half"],
                cfg["shard"],
                cfg["flip_ids"],
                model.parents.tolist(),
            ]
            if cfg.get("v32")
            else 1,
            timm.__version__,
            str(torch.__version__),
            cfg["source"],
            backbone_hash(model),
            manifest,
            cfg["spec"],
            model.pool,
            model.prefix,
            model.dim,
        ]
    )


def save_pt(data, path):
    tmp = path.with_suffix(".partial")
    torch.save(data, tmp)
    os.replace(tmp, path)


class Cached(Dataset):
    """Lazy CPU shards. No dataset traversal during construction."""

    def __init__(self, dataset, model, root, cfg, manifest):
        if model.unfreeze or cfg["augment"] != "none":
            raise ValueError("不可缓存")
        self.dataset = dataset
        self.model = model
        self.root = root / cache_key(model, cfg, manifest)
        self.root.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.dataset)

    @torch.no_grad()
    def __getitem__(self, i):
        path = self.root / f"{i}.pt"
        if not path.exists():
            x, *_ = self.dataset[i]
            h = (
                self.model.extract(x[None].to(self.model.parents.device))[0]
                .cpu()
                .clone()
            )
            save_pt(h, path)
        else:
            h = torch.load(path, map_location="cpu", weights_only=True)
        name, y, z = self.dataset.rows[i]
        return h, y, z, name


import shutil
import time

from .data import dump, sha


class Packed(Dataset):
    """Atomic, resumable shards. Keep pooled features in RAM and map token shards."""

    def __init__(self, dataset, model, root, cfg, manifest, legacy=None):
        if model.unfreeze or any(p.requires_grad for p in model.backbone.parameters()):
            raise ValueError("trainable backbone")
        self.rows = dataset.rows
        if len(self.rows) != len(manifest) or not len(self.rows):
            raise ValueError("manifest")
        if any(
            tuple(m[:2]) != (y, z) or int(model.parents[y]) != z
            for (_, y, z), m in zip(self.rows, manifest)
        ):
            raise ValueError("label index")
        self.root = root / cache_key(model, cfg, manifest)
        self.root.mkdir(parents=True, exist_ok=True)
        self.parts = []
        self.shard = cfg["shard"]
        self.views = cfg["views"]
        tokens = model.pool in ("attention", "multi")
        self.tokens = tokens
        d = model.dim
        size = cfg["spec"]["size"]
        if tokens:
            ph, pw = model.backbone.patch_embed.patch_size
            if cfg["aspect"] == "letterbox":
                d += 1
            d *= size[0] // ph * (size[1] // pw) + model.prefix
        elif model.pool == "mean":
            d *= 2
        estimate = d * len(self.rows) * self.views * (2 if cfg["half"] else 4)
        report = dict(
            bytes_payload=estimate,
            views=self.views,
            seed=cfg["seed"],
            flip_ids=cfg["flip_ids"],
            view_schedule="original; v%3=0,1 jitter .12; v%3=2 crop .88-1; v%3=0 allowed flip",
            expected_forwards=self.views * len(self.rows),
            extract_s=0.0,
            read_s=0.0,
            migrated=0,
            computed=0,
            max_abs_error=0.0,
        )
        print("Cache plan", report, flush=True)
        if estimate > shutil.disk_usage(root).free + sum(
            p.stat().st_size for p in self.root.glob("*.pt")
        ):
            raise OSError("cache space")
        model.eval()
        for start in range(0, len(self.rows), self.shard):
            path = self.root / f"{start}.pt"
            check = path.with_suffix(".sha")
            end = min(start + self.shard, len(self.rows))
            t = time.perf_counter()
            valid = path.exists() and check.exists() and check.read_text() == sha(path)
            report["read_s"] += time.perf_counter() - t
            if not valid:
                t = time.perf_counter()
                batch = []
                for i in range(start, end):
                    old = legacy / f"{i}.pt" if legacy else None
                    if old and old.exists():
                        a = torch.load(old, weights_only=True, map_location="cpu")
                        if a.numel() != d or not a.isfinite().all():
                            raise ValueError("legacy tensor")
                        a = a[None]
                        report["migrated"] += 1
                    else:
                        with torch.no_grad():
                            a = torch.stack(
                                [
                                    model.extract(
                                        dataset.view(i, v)[None].to(
                                            model.parents.device
                                        )
                                    )[0]
                                    .cpu()
                                    .clone()
                                    for v in range(self.views)
                                ]
                            )
                        report["computed"] += self.views
                    if cfg["half"]:
                        b = a.half()
                        torch.testing.assert_close(a, b.float(), atol=1e-4, rtol=6e-4)
                        report["max_abs_error"] = max(
                            report["max_abs_error"], float((a - b.float()).abs().max())
                        )
                        a = b
                    if not a.isfinite().all():
                        raise ValueError("nonfinite cache")
                    batch.append(a)
                save_pt(torch.stack(batch), path)
                check.write_text(sha(path))
                report["extract_s"] += time.perf_counter() - t
            t = time.perf_counter()
            a = torch.load(path, weights_only=True, map_location="cpu", mmap=tokens)
            if a.shape[:2] != (end - start, self.views) or a[0, 0].numel() != d:
                raise ValueError("cache shape")
            self.parts.append(a)
            report["read_s"] += time.perf_counter() - t
        report["bytes_disk"] = sum(p.stat().st_size for p in self.root.glob("*.pt"))
        self.report = report
        dump(
            self.root / "cache.json",
            dict(report, key=self.root.name, spec=cfg["spec"], seed=cfg["seed"]),
        )

    def __len__(self):
        return len(self.rows)

    def fixed(self, i, v=0):
        return self.parts[i // self.shard][i % self.shard, v].float()

    def __getitem__(self, i):
        p, y, z = self.rows[i]
        return (
            self.fixed(i, int(torch.randint(self.views, ())) if self.views > 1 else 0),
            y,
            z,
            p,
        )
