import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from .data_audit import SPLITS, resolve_image_path
from .io_utils import sha256_file


def load_audited_manifest(audit_dir: Path) -> tuple[dict, dict]:
    audit = json.loads((audit_dir / "audit.json").read_text(encoding="utf-8"))
    if audit["automated_audit_blockers"]:
        raise ValueError(f"Manifest audit failed: {audit['automated_audit_blockers']}")
    for filename, key in (("manifest.csv", "manifest_sha256"), ("labels.json", "labels_sha256")):
        if sha256_file(audit_dir / filename) != audit[key]:
            raise ValueError(f"Audit hash mismatch: {filename}")
    labels = json.loads((audit_dir / "labels.json").read_text(encoding="utf-8"))
    return audit, labels


class GroceryDataset(Dataset):
    def __init__(self, data_root: Path, audit_dir: Path, split: str, transform):
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}")
        self.root = data_root.resolve()
        self.audit, self.labels = load_audited_manifest(audit_dir)
        self.split = split
        self.transform = transform
        with (audit_dir / "manifest.csv").open(encoding="utf-8", newline="") as handle:
            self.records = [row for row in csv.DictReader(handle) if row["split"] == split]
        if len(self.records) != self.audit["splits"][split]["valid"]:
            raise ValueError(f"Manifest count mismatch for {split}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        path = resolve_image_path(self.root, row["relative_path"])
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != row["sha256"]:
            raise ValueError(f"Image changed since audit: {row['relative_path']}")
        with Image.open(BytesIO(content)) as image:
            tensor = self.transform(image)
        return {
            "image": tensor, "fine_idx": int(row["fine_idx"]), "coarse_idx": int(row["coarse_idx"]),
            "sample_id": row["sample_id"], "relative_path": row["relative_path"],
        }


def make_loader(dataset, *, batch_size: int, seed: int, shuffle: bool = False, workers: int = 0) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      generator=torch.Generator().manual_seed(seed))
