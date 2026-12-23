from pathlib import Path

import numpy as np
import pytest

from src.data_audit import Sample, duplicate_groups, near_duplicates, parse_classes, resolve_image_path


HEADER = "Class Name (str),Class ID (int),Coarse Class Name (str),Coarse Class ID (int)\n"


def test_label_indices_follow_ids_and_parent_mapping(tmp_path):
    source = tmp_path / "classes.csv"
    source.write_text(HEADER + 'Beta,33,Root B,8\nAlpha,5,Root A,3\n"Alpha, green",12,Root A,3\n', encoding="utf-8")
    mapping = parse_classes(source)
    assert [c["fine_id"] for c in mapping["fine_classes"]] == [5, 12, 33]
    assert [c["fine_name"] for c in mapping["fine_classes"]] == ["Alpha", "Alpha, green", "Beta"]
    assert [c["coarse_id"] for c in mapping["coarse_classes"]] == [3, 8]
    assert mapping["fine_to_coarse"] == [0, 0, 1]


@pytest.mark.parametrize(("rows", "message"), [
    ("A,1,Root,3\nB,1,Other,7\n", "Repeated fine ID"),
    ("A,1,Root,3\nB,2,Other,3\n", "Conflicting names"),
])
def test_label_conflicts_are_rejected(tmp_path, rows, message):
    source = tmp_path / "classes.csv"
    source.write_text(HEADER + rows, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        parse_classes(source)


@pytest.mark.parametrize("text", ["", "/outside.jpg", "..\\outside.jpg", "x/../outside.jpg",
                                   "C:outside.jpg", "\\\\host\\share\\outside.jpg", "x.jpg:stream"])
def test_paths_reject_external_or_special_locations(tmp_path, text):
    with pytest.raises(ValueError, match="Unsafe"):
        resolve_image_path(tmp_path, text)


def test_paths_accept_official_separators(tmp_path):
    expected = Path(tmp_path) / "train" / "Fruit" / "image.jpg"
    assert resolve_image_path(tmp_path, "train/Fruit/image.jpg") == expected
    assert resolve_image_path(tmp_path, "train\\Fruit\\image.jpg") == expected


def sample(split, name, digest):
    return Sample(f"{split}:{name}", name, split, 0, 0, 0, 0, digest, 10, 10, "JPEG", "RGB")


def test_exact_duplicate_checks_path_and_content_independently():
    a = sample("train", "train/A.jpg", "same")
    b = sample("val", "TRAIN/a.jpg", "different")
    c = sample("test", "test/c.jpg", "same")
    groups = duplicate_groups([a, b, c])
    assert [(row["match"], row["cross_split"]) for row in groups] == [("path", True), ("sha256", True)]


def test_near_duplicate_band_search_includes_boundary_and_excludes_exact_bytes():
    a = sample("train", "train/a.jpg", "a")
    b = sample("val", "val/b.jpg", "b")
    c = sample("test", "test/c.jpg", "a")
    thumb = np.zeros((32, 32, 3), dtype=np.int16)
    six_different_bits = sum(1 << bit for bit in (0, 9, 18, 27, 36, 45))
    fingerprints = [(0, thumb), (six_different_bits, thumb + 3), (0, thumb)]
    assert near_duplicates([a, b, c], fingerprints, max_distance=5) == []
    candidates = near_duplicates([a, b, c], fingerprints, max_distance=6)
    assert len(candidates) == 2
    assert {row["dhash_distance"] for row in candidates} == {6}
    assert {row["thumbnail_mae_0_255"] for row in candidates} == {3.0}
