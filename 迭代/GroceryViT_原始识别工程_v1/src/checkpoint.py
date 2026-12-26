from pathlib import Path

import torch

from .io_utils import atomic_write
from .models import GroceryClassifier


def save_checkpoint(path: Path, model: GroceryClassifier, *, identity: dict,
                    progress: dict, optimizer=None) -> None:
    """Save an atomic full-model checkpoint. Callers supply their experiment and progress state."""
    payload = {
        "format_version": 1, "model_id": model.model_id, "unfreeze_blocks": model.unfreeze_blocks,
        "pretrained_backbone_sha256": model.weight_sha256, "preprocess": model.preprocess.as_dict(),
        "identity": identity, "progress": progress, "model": model.state_dict(),
        "optimizer": None if optimizer is None else optimizer.state_dict(),
    }
    atomic_write(path, lambda handle: torch.save(payload, handle))


def restore_checkpoint(path: Path, labels: dict, *, expected_identity: dict,
                       device: torch.device) -> tuple[GroceryClassifier, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format_version"] != 1 or payload["identity"] != expected_identity:
        raise ValueError("Checkpoint identity or format does not match this run")
    model = GroceryClassifier(payload["model_id"], labels, path.parent, seed=0,
                              unfreeze_blocks=payload["unfreeze_blocks"], _from_checkpoint=True)
    if model.preprocess.as_dict() != payload["preprocess"]:
        raise ValueError("Checkpoint preprocessing differs from the current setup")
    model.load_state_dict(payload["model"], strict=True)
    model.weight_sha256 = payload["pretrained_backbone_sha256"]
    return model.to(device), payload
