"""Restore public GroceryViT experiment data from the v1-v5 release."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "发布清单"
URL = "https://github.com/CheskPoint/-Transformer-/releases/download/groceryvit-editions/"

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def restore(versions, assets, dest):
    dest = dest.resolve()
    packages = json.loads((INDEX / "packages.json").read_text(encoding="utf8"))
    groups = {}
    for version in versions:
        records = json.loads((INDEX / (version + ".json")).read_text(encoding="utf8"))
        for relative, (name, checksum, size) in records.items():
            path = (dest / relative).resolve()
            if not path.is_relative_to(dest):
                raise ValueError(relative)
            if path.exists():
                if path.stat().st_size == size and digest(path) == checksum:
                    continue
                raise FileExistsError(f"Existing file differs: {path}")
            groups.setdefault(name, {}).setdefault(checksum, []).append(path)
    with tempfile.TemporaryDirectory(prefix="grocery-release-") as temp:
        for name, entries in sorted(groups.items()):
            pack = (assets or Path(temp)) / name
            print(name, flush=True)
            if assets is None:
                with urllib.request.urlopen(URL + name, timeout=180) as response, pack.open("wb") as output:
                    shutil.copyfileobj(response, output, 1024 * 1024)
            if digest(pack) != packages[name]["sha256"]:
                raise ValueError("Archive checksum mismatch: " + name)
            with ZipFile(pack) as archive:
                for checksum, targets in entries.items():
                    for target in targets:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as fp:
                            scratch = Path(fp.name)
                        try:
                            with archive.open(checksum) as src, scratch.open("wb") as dst:
                                shutil.copyfileobj(src, dst, 1024 * 1024)
                            if digest(scratch) != checksum:
                                raise ValueError(str(target))
                            os.replace(scratch, target)
                        finally:
                            scratch.unlink(missing_ok=True)
            if assets is None:
                pack.unlink()
    print("Verified all requested files.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    supported = ['dataset', 'v1', 'v2', 'v3', 'v3.1', 'v3.2', 'v4', 'v4.1', 'v4.2', 'v4.3', 'v5']
    parser.add_argument("--version", nargs="+", choices=supported, default=supported)
    parser.add_argument("--assets", type=Path, help="Local folder containing downloaded ZIP parts")
    args = parser.parse_args()
    restore(args.version, args.assets, ROOT)
