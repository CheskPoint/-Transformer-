import os

import timm
import torch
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
            1,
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
