import csv
import hashlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from io import BytesIO
from itertools import combinations
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
from PIL import Image, ImageOps


SPLITS = ("train", "val", "test")
CLASS_COLUMNS = ("Class Name (str)", "Class ID (int)", "Coarse Class Name (str)", "Coarse Class ID (int)")


@dataclass(frozen=True)
class Sample:
    sample_id: str
    relative_path: str
    split: str
    fine_id: int
    coarse_id: int
    fine_idx: int
    coarse_idx: int
    sha256: str
    width: int
    height: int
    image_format: str
    original_mode: str


def parse_classes(path: Path) -> dict:
    fine = {}
    coarse = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if not set(CLASS_COLUMNS) <= set(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected columns {CLASS_COLUMNS}, got {reader.fieldnames}")
        for row in reader:
            try:
                fine_name, fine_id_text, coarse_name, coarse_id_text = (row[key].strip() for key in CLASS_COLUMNS)
                fine_id, coarse_id = int(fine_id_text), int(coarse_id_text)
                if not fine_name or not coarse_name or min(fine_id, coarse_id) < 0:
                    raise ValueError("Missing name or negative label ID")
                if fine_id in fine:
                    raise ValueError(f"Repeated fine ID {fine_id}")
                if coarse_id in coarse and coarse[coarse_id] != coarse_name:
                    raise ValueError(f"Conflicting names for coarse ID {coarse_id}")
            except (ValueError, AttributeError) as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error
            fine[fine_id] = (fine_name, coarse_id)
            coarse[coarse_id] = coarse_name
    if not fine:
        raise ValueError(f"No classes in {path}")
    fine_idx = {label: index for index, label in enumerate(sorted(fine))}
    coarse_idx = {label: index for index, label in enumerate(sorted(coarse))}
    return {
        "fine_classes": [{"fine_id": k, "fine_idx": fine_idx[k], "fine_name": fine[k][0],
                          "coarse_id": fine[k][1], "coarse_idx": coarse_idx[fine[k][1]]} for k in fine_idx],
        "coarse_classes": [{"coarse_id": k, "coarse_idx": coarse_idx[k], "coarse_name": coarse[k]}
                           for k in coarse_idx],
        "fine_to_coarse": [coarse_idx[fine[k][1]] for k in fine_idx],
    }


def resolve_image_path(root: Path, text: str) -> Path:
    """Keep the official separators in the manifest and check both POSIX and Windows semantics."""
    normalized = text.replace("\\", "/")
    relative = PurePosixPath(normalized)
    if (not text or not relative.parts or relative.is_absolute() or PureWindowsPath(text).drive
            or ".." in relative.parts or ":" in normalized):
        raise ValueError(f"Unsafe dataset image path: {text!r}")
    resolved = root.joinpath(*relative.parts).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Image path escapes dataset root: {text!r}")
    return resolved


def fingerprint(image: Image.Image) -> tuple[int, np.ndarray]:
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = np.packbits(gray[:, 1:] > gray[:, :-1])
    thumb = np.asarray(image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.int16)
    return int.from_bytes(bits.tobytes(), "big"), thumb


def audit_samples(root: Path, mapping: dict, official: dict[str, str]) -> tuple:
    root = root.resolve()
    samples, issues, fingerprints = [], [], []
    declared = Counter()
    fine = {row["fine_id"]: row for row in mapping["fine_classes"]}
    observed_members = set()

    for split in SPLITS:
        with (root / f"{split}.txt").open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            for fields in reader:
                if not fields or not any(field.strip() for field in fields):
                    continue
                declared[split] += 1
                relative = fields[0].strip()
                try:
                    if len(fields) != 3:
                        raise ValueError(f"Expected three fields, got {len(fields)}")
                    fine_id, coarse_id = (int(field.strip()) for field in fields[1:])
                    label = fine.get(fine_id)
                    if label is None or coarse_id != label["coarse_id"]:
                        raise ValueError(f"Unknown fine ID or inconsistent fine/coarse pair: {fine_id}, {coarse_id}")
                    path = resolve_image_path(root, relative)
                    member = f"dataset/{path.relative_to(root).as_posix()}"
                    observed_members.add(member)
                    content = path.read_bytes()
                    digest = hashlib.sha256(content).hexdigest()
                    if digest != official.get(member):
                        raise ValueError("Image bytes do not match the pinned official inventory")
                    with Image.open(BytesIO(content)) as image:
                        image.load()
                        image_format, original_mode = image.format, image.mode
                        oriented = ImageOps.exif_transpose(image)
                        width, height = oriented.size
                        signature = fingerprint(oriented)
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
                    issues.append({"split": split, "line": reader.line_num, "relative_path": relative,
                                   "issue": str(error)})
                    continue
                sample_id = hashlib.sha256(f"{split}\0{relative}".encode("utf-8")).hexdigest()
                samples.append(Sample(sample_id, relative, split, fine_id, coarse_id, label["fine_idx"],
                                      label["coarse_idx"], digest, width, height, image_format, original_mode))
                fingerprints.append(signature)
    return samples, issues, fingerprints, declared, observed_members


def duplicate_groups(samples: list[Sample]) -> list[dict]:
    groups = []
    for field, key_fn in (
        ("path", lambda sample: PurePosixPath(sample.relative_path.replace("\\", "/")).as_posix().casefold()),
        ("sha256", lambda sample: sample.sha256),
    ):
        by_key = defaultdict(list)
        for sample in samples:
            by_key[key_fn(sample)].append(sample)
        for key, entries in sorted(by_key.items()):
            if len(entries) > 1:
                groups.append({"match": field, "key": key, "cross_split": len({s.split for s in entries}) > 1,
                               "samples": [asdict(sample) for sample in entries]})
    return groups


def near_duplicates(samples: list[Sample], fingerprints: list[tuple[int, np.ndarray]],
                    max_distance: int = 6) -> list[dict]:
    """At distance <= d, two 64-bit dHashes share at least one of d+1 bands."""
    if not 0 <= max_distance <= 8:
        raise ValueError("dHash candidate distance must lie in [0, 8]")
    band_count = max_distance + 1
    boundaries = [64 * index // band_count for index in range(band_count + 1)]
    bands = [defaultdict(list) for _ in range(band_count)]
    for index, (dhash, _) in enumerate(fingerprints):
        for band, bucket in enumerate(bands):
            start, end = boundaries[band:band + 2]
            bucket[(dhash >> start) & ((1 << (end - start)) - 1)].append(index)
    pairs = set()
    for bucket in bands:
        for indices in bucket.values():
            for left, right in combinations(indices, 2):
                if samples[left].split != samples[right].split:
                    pairs.add((left, right))

    candidates = []
    for left, right in pairs:
        a, b = samples[left], samples[right]
        lhash, lthumb = fingerprints[left]
        rhash, rthumb = fingerprints[right]
        distance = (lhash ^ rhash).bit_count()
        if distance <= max_distance and a.sha256 != b.sha256:
            candidates.append({
                "dhash_distance": distance, "thumbnail_mae_0_255": round(float(np.abs(lthumb - rthumb).mean()), 4),
                "sample_id_a": a.sample_id, "sample_id_b": b.sample_id,
                "split_a": a.split, "split_b": b.split,
                "fine_id_a": a.fine_id, "fine_id_b": b.fine_id,
                "path_a": a.relative_path, "path_b": b.relative_path,
            })
    return sorted(candidates, key=lambda row: (
        row["dhash_distance"], row["thumbnail_mae_0_255"], row["sample_id_a"], row["sample_id_b"]
    ))
