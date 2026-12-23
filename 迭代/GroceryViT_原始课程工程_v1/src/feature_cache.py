from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path

import PIL
import timm
import torch
import torchvision

from .io_utils import atomic_write
from .models import DEIT_VARIANT, GroceryClassifier


@dataclass(frozen=True)
class CacheKey:
    manifest_sha256: str
    split: str
    backbone: str
    weight_sha256: str
    preprocess: dict
    feature_dim: int
    device: str
    dataset_commit: str = ""
    subset_sha256: str = ""
    labels_sha256: str = ""
    architecture: str = ""

    def metadata(self) -> dict:
        return {
            **asdict(self), "format_version": 2, "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__), "timm": timm.__version__, "pillow": PIL.__version__,
        }

    def filename(self) -> str:
        payload = json.dumps(self.metadata(), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest() + ".pt"


def cache_key(model: GroceryClassifier, audit: dict, split: str, device: torch.device,
              *, subset_sha256: str = "") -> CacheKey:
    if model.model_id in ("M4", "M5") or model.backbone.training or not model.weight_sha256:
        raise ValueError("A feature cache requires a frozen eval backbone with verified weights")
    return CacheKey(audit["manifest_sha256"], split, model.backbone_name, model.weight_sha256,
                    model.preprocess.as_dict(), model.feature_dim, str(device),
                    audit["dataset_commit"], subset_sha256 or audit["manifest_sha256"],
                    audit["labels_sha256"], "resnet18.fc_identity" if model.model_id == "M1"
                    else DEIT_VARIANT + ".num_classes=0")


def _expected_index(records: list[dict]) -> tuple:
    return ([row["sample_id"] for row in records], torch.tensor([int(row["fine_idx"]) for row in records]),
            torch.tensor([int(row["coarse_idx"]) for row in records]))


def _validate(payload: dict, key: CacheKey, records: list[dict]) -> None:
    if payload["metadata"] != key.metadata():
        raise ValueError("Feature cache metadata mismatch")
    ids, fine, coarse = _expected_index(records)
    if (payload["sample_ids"] != ids or not torch.equal(payload["fine"], fine)
            or not torch.equal(payload["coarse"], coarse)):
        raise ValueError("Feature cache sample order or labels do not match the manifest")
    features = payload["features"]
    if (features.shape != (len(ids), key.feature_dim) or features.dtype != torch.float32
            or not torch.isfinite(features).all()):
        raise ValueError("Feature cache contains invalid features")


def save_features(directory: Path, key: CacheKey, records: list[dict], features: torch.Tensor,
                  sample_ids: list[str], fine: torch.Tensor, coarse: torch.Tensor) -> Path:
    payload = {"metadata": key.metadata(), "sample_ids": sample_ids, "fine": fine.detach().cpu(),
               "coarse": coarse.detach().cpu(), "features": features.detach().cpu()}
    _validate(payload, key, records)
    path = directory / key.filename()
    atomic_write(path, lambda handle: torch.save(payload, handle))
    return path


def load_features(directory: Path, key: CacheKey, records: list[dict]) -> dict:
    path = directory / key.filename()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _validate(payload, key, records)
    return payload
