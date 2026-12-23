"""Independent read-only checks. No model imports."""

from pathlib import Path
from collections import Counter
import csv, hashlib, os, json, statistics
from PIL import Image

os.chdir(Path(__file__).resolve().parent)


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify():
    data = rows("release/manifest.csv")
    keys = {r["key"] for r in data}
    assert len(keys) == len(data) == len({r["sha256"] for r in data}) == 200
    assert Counter(r["scene"] for r in data) == dict(
        regular=60, similar=40, complex=30, calibration=30, unknown=40
    )
    groups = {}
    for r in data:
        assert sha(r["path"]) == r["sha256"]
        with Image.open(r["path"]) as im:
            im.load()
            assert im.size == (int(r["width"]), int(r["height"]))
        assert all(
            r[k]
            for k in (
                "author",
                "url",
                "license_url",
                "evidence",
                "download",
                "credit",
                "entity_proxy",
            )
        )
        for k in ("source_group", "entity_proxy", "url", "original", "sha1_original"):
            assert groups.setdefault((k, r[k]), r["split"]) == r["split"]
        if r["source"] == "OpenImages":
            assert groups.setdefault(("profile", r["credit"]), r["split"]) == r["split"]
    staging = rows("staging_history.csv")
    assert keys <= {r["key"] for r in staging if r["exact_history"] == r["flag"] == "0"}
    assert all(not {r["first"], r["second"]} <= keys for r in rows("staging_pairs.csv"))
    sources = rows("tables/source_hashes.csv")
    for r in sources:
        assert sha(r["file"]) == r["sha256"], r["file"]
    for row in rows("tables/head_means.csv"):
        g = [
            r
            for r in rows("tables/heads.csv")
            if r["model"] == row["model"] and r["mode"] == row["mode"]
        ]
        for k in (
            "fine_accuracy",
            "same_parent_errors",
            "fcc",
            "coverage",
            "wrong_rate",
            "fine_ece_10",
            "fine_nll",
            "fine_brier",
        ):
            assert abs(statistics.mean(float(r[k]) for r in g) - float(row[k])) < 1e-10
    print(
        "checked",
        len(data),
        "images,",
        len(sources),
        "archive hashes and all head means",
    )
    for split in ("known_test", "calibration", "unknown_test"):
        v = [r for r in data if r["split"] == split]
        print(
            split,
            len(v),
            len(set(r["true_label"] for r in v)),
            "labels",
            len(set(r["source_group"] for r in v)),
            "groups",
            dict(Counter(r["source"] for r in v)),
        )


if __name__ == "__main__":
    verify()
