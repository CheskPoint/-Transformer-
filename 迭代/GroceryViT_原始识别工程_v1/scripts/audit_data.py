import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, fields
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from src.data_audit import SPLITS, Sample, audit_samples, duplicate_groups, near_duplicates, parse_classes, resolve_image_path
from src.io_utils import sha256_file, write_csv, write_json


NEAR_FIELDS = ("dhash_distance", "thumbnail_mae_0_255", "sample_id_a", "sample_id_b", "split_a", "split_b",
               "fine_id_a", "fine_id_b", "path_a", "path_b")


def load_official(provenance: Path) -> tuple[dict, dict]:
    environment = json.loads((provenance / "environment.json").read_text(encoding="utf-8"))
    official_path = provenance / "official_member_sha256.json"
    dataset = environment.get("dataset", {})
    if not dataset or sha256_file(official_path) != dataset["inventory_sha256"]:
        raise ValueError("Missing or mismatching P0 dataset provenance")
    return json.loads(official_path.read_text(encoding="utf-8")), dataset


def verify_metadata(root: Path, official: dict) -> dict:
    hashes = {}
    for name in ("classes.csv", *(f"{split}.txt" for split in SPLITS)):
        digest = sha256_file(root / name)
        if digest != official[f"dataset/{name}"]:
            raise ValueError(f"{name} differs from the verified upstream archive")
        hashes[name] = digest
    return hashes


def summarize(samples, mapping: dict, declared: Counter) -> tuple[dict, dict, list, list]:
    coverage, sizes, distributions = {}, Counter(), {}
    size_rows = []
    grouped = {split: [sample for sample in samples if sample.split == split] for split in SPLITS}
    for level in ("fine", "coarse"):
        distributions[level] = []
        classes = mapping[f"{level}_classes"]
        for label in classes:
            key = f"{level}_id"
            counts = {split: sum(getattr(sample, key) == label[key] for sample in group)
                      for split, group in grouped.items()}
            distributions[level].append({**label, **counts})
    for split, group in grouped.items():
        coverage[split] = {"listed": declared[split], "valid": len(group)}
        for level in ("fine", "coarse"):
            key = f"{level}_id"
            observed = sorted({getattr(sample, key) for sample in group})
            missing = [row[key] for row in mapping[f"{level}_classes"] if row[key] not in observed]
            coverage[split][level] = {"unique": len(observed), "observed_ids": observed, "missing_ids": missing}
        dimensions = Counter((s.width, s.height) for s in group)
        sizes.update(dimensions)
        size_rows.extend({"split": split, "width": w, "height": h, "count": count}
                         for (w, h), count in sorted(dimensions.items()))
    dimension_stats = {
        "unique_sizes": len(sizes),
        "most_frequent_sizes": [{"width": w, "height": h, "count": count}
                                for (w, h), count in sizes.most_common(10)],
    }
    return coverage, dimension_stats, distributions, size_rows


def plot_audit(output: Path, distributions: dict, samples: list[Sample]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    for level, rows in distributions.items():
        fig, ax = plt.subplots(figsize=(12, max(6, len(rows) * 0.24)), layout="constrained")
        y = np.arange(len(rows))
        for index, (split, color) in enumerate(zip(SPLITS, ("#2a6f97", "#ee9b00", "#42865b"))):
            ax.barh(y + (index - 1) * 0.25, [row[split] for row in rows], height=0.23, label=split, color=color)
        ax.set(yticks=y, yticklabels=[f"{row[f'{level}_id']}  {row[f'{level}_name']}" for row in rows],
               xlabel="Valid listed images", title=f"Official split distribution by {level} class")
        ax.invert_yaxis()
        ax.tick_params(axis="y", labelsize=8)
        ax.legend(loc="lower right")
        fig.savefig(output / f"{level}_class_distribution.png", dpi=130)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, attribute in zip(axes, ("width", "height")):
        combined = [getattr(s, attribute) for s in samples]
        bins = np.histogram_bin_edges(combined, bins=20)
        for split in SPLITS:
            axis.hist([getattr(s, attribute) for s in samples if s.split == split],
                      bins=bins, histtype="step", linewidth=1.5, label=split)
        axis.set(xlabel=f"Image {attribute} (px)", ylabel="Images")
        axis.legend()
    fig.savefig(output / "image_dimensions.png", dpi=150)
    plt.close(fig)


def review_sheets(output: Path, root: Path, candidates: list[dict]) -> int:
    """Rank visual inspection by RGB thumbnail error and preserve candidate IDs in the companion CSV."""
    ranked = sorted(candidates, key=lambda row: row["thumbnail_mae_0_255"])[:48]
    review_rows = [{"rank": index, **row} for index, row in enumerate(ranked, 1)]
    write_csv(output / "near_duplicate_review_queue.csv", ("rank", *NEAR_FIELDS), review_rows)
    for start in range(0, len(review_rows), 8):
        page = review_rows[start:start + 8]
        sheet = Image.new("RGB", (820, 182 * ((len(page) + 1) // 2)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(page):
            x, y = (index % 2) * 410, (index // 2) * 182
            draw.text((x + 8, y + 5), f"#{row['rank']}  dHash: {row['dhash_distance']}  RGB MAE: {row['thumbnail_mae_0_255']}",
                      fill="black")
            for offset, suffix in enumerate(("a", "b")):
                with Image.open(resolve_image_path(root, row[f"path_{suffix}"])) as raw:
                    thumb = ImageOps.contain(ImageOps.exif_transpose(raw).convert("RGB"), (192, 136))
                left = x + 7 + offset * 202
                sheet.paste(thumb, (left, y + 23))
                draw.text((left, y + 161), f"{row[f'split_{suffix}']} / fine {row[f'fine_id_{suffix}']}", fill="black")
        sheet.save(output / f"near_duplicate_review_{start // 8 + 1:02d}.jpg", quality=92)
    return len(ranked)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--provenance-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dhash-max-distance", type=int, choices=range(9), default=6)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    root, output = args.data_root.resolve(), args.output_dir
    official, provenance = load_official(args.provenance_dir)
    metadata = verify_metadata(root, official)
    mapping = parse_classes(root / "classes.csv")
    samples, issues, fingerprints, declared, observed = audit_samples(root, mapping, official)
    exact = duplicate_groups(samples)
    candidates = near_duplicates(samples, fingerprints, args.dhash_max_distance)
    coverage, sizes, distributions, size_rows = summarize(samples, mapping, declared)
    unlisted = sorted(
        member for member in official.keys() - observed
        if any(member.startswith(f"dataset/{split}/") for split in SPLITS)
    )
    cross_split = {key: sum(row["match"] == key and row["cross_split"] for row in exact) for key in ("path", "sha256")}
    blockers = []
    if issues:
        blockers.append(f"{len(issues)} invalid entries")
    if any(cross_split.values()):
        blockers.append("Cross-split exact duplicates require investigation")
    if any(row["match"] == "path" for row in exact):
        blockers.append("Repeated paths in the official lists")
    if any(coverage["train"][level]["missing_ids"] for level in ("fine", "coarse")):
        blockers.append("Training list does not cover the official label set")
    if any(split["listed"] == 0 for split in coverage.values()):
        blockers.append("Empty split")

    write_json(output / "labels.json", mapping)
    write_csv(output / "manifest.csv", [field.name for field in fields(Sample)], map(asdict, samples))
    write_csv(output / "issues.csv", ("split", "line", "relative_path", "issue"), issues)
    write_json(output / "exact_duplicate_groups.json", exact)
    write_csv(output / "near_duplicate_candidates.csv", NEAR_FIELDS, candidates)
    write_csv(output / "dimensions.csv", ("split", "width", "height", "count"), size_rows)
    for level, rows in distributions.items():
        write_csv(output / f"{level}_class_counts.csv", list(rows[0]), rows)
    write_json(output / "official_unlisted_members.json", unlisted)
    reviewed_queue_size = review_sheets(output, root, candidates)
    if samples:
        plot_audit(output, distributions, samples)
    report = {
        "command": [sys.executable, "-m", "scripts.audit_data", *sys.argv[1:]],
        "dataset_commit": provenance["commit"],
        "metadata_sha256": metadata,
        "manifest_sha256": sha256_file(output / "manifest.csv"),
        "labels_sha256": sha256_file(output / "labels.json"),
        "total_valid": len(samples),
        "fine_classes": len(mapping["fine_classes"]),
        "coarse_classes": len(mapping["coarse_classes"]),
        "splits": coverage,
        "sizes": sizes,
        "image_formats": dict(Counter(sample.image_format for sample in samples)),
        "image_modes": dict(Counter(sample.original_mode for sample in samples)),
        "invalid_rows": len(issues),
        "cross_split_exact_groups": cross_split,
        "same_split_exact_groups": sum(not group["cross_split"] for group in exact),
        "near_duplicate_candidates": len(candidates),
        "contact_sheet_pairs": reviewed_queue_size,
        "near_duplicate_rule": (f"64-bit horizontal dHash Hamming distance <= {args.dhash_max_distance}, "
                                "distinct byte SHA-256, cross split"),
        "near_duplicate_status": "needs visual review" if candidates else "no pairs at this threshold",
        "unlisted_official_members": len(unlisted),
        "automated_audit_blockers": blockers,
    }
    write_json(output / "audit.json", report)
    brief = {k: v for k, v in report.items() if k not in ("splits",)}
    brief["splits"] = {
        split: {"listed": row["listed"], "valid": row["valid"],
                **{level: row[level]["unique"] for level in ("fine", "coarse")}}
        for split, row in coverage.items()
    }
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return int(bool(blockers))


if __name__ == "__main__":
    raise SystemExit(main())
