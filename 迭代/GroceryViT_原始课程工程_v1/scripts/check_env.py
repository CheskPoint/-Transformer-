import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from src.io_utils import sha256_file, write_json
from src.sources import (
    DATASET_ARCHIVE_URL, DATASET_COMMIT, DATASET_REPO, WEIGHTS, fetch, require_weight, zip_commit,
)


MEMBER_PREFIXES = ("dataset/train/", "dataset/val/", "dataset/test/")
MEMBER_NAMES = {"LICENSE", "dataset/classes.csv", "dataset/train.txt", "dataset/val.txt", "dataset/test.txt"}


def archive_inventory(path: Path) -> dict[str, str]:
    inventory = {}
    with ZipFile(path) as archive:
        for member in archive.infolist():
            relative = member.filename.partition("/")[2]
            if member.is_dir() or not (relative in MEMBER_NAMES or relative.startswith(MEMBER_PREFIXES)):
                continue
            if relative in inventory:
                raise ValueError(f"Repeated ZIP member: {relative}")
            with archive.open(member) as handle:
                inventory[relative] = hashlib.file_digest(handle, "sha256").hexdigest()
    if not MEMBER_NAMES <= inventory.keys():
        raise ValueError("Missing a split, classes.csv or LICENSE inside the ZIP")
    return inventory


def verify_archive(local: Path, output: Path) -> dict:
    if zip_commit(local) != DATASET_COMMIT:
        raise ValueError(f"Local archive comment does not match {DATASET_COMMIT}")
    local_inventory = archive_inventory(local)
    with TemporaryDirectory(prefix="groceryvit-official-") as temporary:
        canonical = Path(temporary) / "official.zip"
        fetch(DATASET_ARCHIVE_URL, canonical, validate_official_commit)
        canonical_inventory = archive_inventory(canonical)
        canonical_digest = sha256_file(canonical)
        if local_inventory != canonical_inventory:
            differing = sorted(
                name for name in local_inventory.keys() | canonical_inventory.keys()
                if local_inventory.get(name) != canonical_inventory.get(name)
            )
            write_json(output / "archive_mismatch.json", differing)
            raise ValueError(f"{len(differing)} local archive members differ from the pinned upstream ZIP")
    inventory_path = output / "official_member_sha256.json"
    write_json(inventory_path, dict(sorted(canonical_inventory.items())))
    return {
        "repository": DATASET_REPO,
        "commit": DATASET_COMMIT,
        "license": "MIT (repository LICENSE)",
        "license_sha256": canonical_inventory["LICENSE"],
        "included": sorted(MEMBER_NAMES) + list(MEMBER_PREFIXES),
        "acquisition": "Existing workstation ZIP, checked against a fresh commit-pinned GitHub ZIP download",
        "local_archive": str(local.resolve()),
        "local_archive_sha256": sha256_file(local),
        "official_archive_url": DATASET_ARCHIVE_URL,
        "official_archive_sha256": canonical_digest,
        "matching_member_sha256_count": len(canonical_inventory),
        "inventory_sha256": sha256_file(inventory_path),
    }


def validate_official_commit(path: Path) -> None:
    commit = zip_commit(path)
    if commit != DATASET_COMMIT:
        raise ValueError(f"Unexpected pinned upstream ZIP comment: {commit!r}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, default=Path("data/weights"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    import psutil
    import timm
    import torch
    import torchvision

    packages = ["pip", "torch", "torchvision", "timm", "safetensors", "huggingface-hub",
                "numpy", "Pillow", "matplotlib", "psutil", "pytest", "PyYAML"]
    versions = {name: importlib.metadata.version(name) for name in packages}
    versions.update(torch=torch.__version__, torchvision=torchvision.__version__, timm=timm.__version__)
    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(Path.cwd())
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False) if shutil.which("git") else None
    windows_hardware = {}
    if platform.system() == "Windows":
        probe = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             "@{cpu=@(Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name);"
             " video=@(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion)}"
             " | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=20, check=False,
        )
        windows_hardware = json.loads(probe.stdout) if probe.returncode == 0 else {"error": probe.stderr}
    torch.set_num_threads(4)
    x = torch.ones(64, 64)
    nms = torchvision.ops.nms(torch.tensor([[0., 0., 1., 1.]]), torch.tensor([1.]), 0.5)
    report = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, "-m", "scripts.check_env", *sys.argv[1:]],
        "project_root": str(Path.cwd()),
        "git_commit_at_check": git.stdout.strip() if git and git.returncode == 0 else None,
        "python": sys.version,
        "python_executable": sys.executable,
        "base_python_prefix": sys.base_prefix,
        "isolated_venv": sys.prefix != sys.base_prefix,
        "platform": platform.platform(),
        "versions": versions,
        "cpu": {"name": windows_hardware.get("cpu", [platform.processor()])[0],
                "physical": psutil.cpu_count(logical=False),
                "logical": psutil.cpu_count(), "verified_threads": torch.get_num_threads()},
        "ram": {"total_bytes": memory.total, "available_bytes": memory.available},
        "disk": {"total_bytes": disk.total, "free_bytes": disk.free},
        "accelerator": {"video_controllers": windows_hardware.get("video"),
                        "hardware_probe_error": windows_hardware.get("error"),
                        "cuda_available": torch.cuda.is_available(),
                        "cuda_build": torch.version.cuda, "default_device": "cpu"},
        "runtime_checks": {"torch_matmul_scalar": (x @ x)[0, 0].item(),
                           "torchvision_nms_indices": nms.tolist()},
        "dataset_root": str(args.data_root.resolve()),
        "dataset_root_has_expected_metadata": all(
            (args.data_root / filename).is_file() for filename in ("train.txt", "val.txt", "test.txt", "classes.csv")
        ),
        "weights": {},
        "errors": {},
    }
    if not report["dataset_root_has_expected_metadata"]:
        report["errors"]["dataset_root"] = "Expected split files/classes.csv are missing"
    for model, source in WEIGHTS.items():
        try:
            path, digest = require_weight(args.weights_dir, model, download=True)
            report["weights"][model] = {"url": source.url, "file": str(path), "bytes": path.stat().st_size,
                                         "sha256": digest, "expected_digest": source.sha256}
        except (OSError, ValueError, RuntimeError) as error:
            report["errors"][model] = str(error)
    try:
        report["dataset"] = verify_archive(args.archive, args.output_dir)
    except (OSError, ValueError, RuntimeError) as error:
        report["errors"]["dataset_archive"] = str(error)

    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], encoding="utf-8")
    (args.output_dir / "pip-freeze.txt").write_text(freeze, encoding="utf-8")
    write_json(args.output_dir / "environment.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
