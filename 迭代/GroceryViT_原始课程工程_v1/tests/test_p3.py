from dataclasses import replace

import pytest

from src.feature_cache import CacheKey
from src.metrics import classification_metrics


def test_cache_invalidation():
    key = CacheKey("full", "train", "deit", "weights", {"size":224}, 192, "cpu",
                   "revision", "subset", "labels", "architecture")
    for field in ("manifest_sha256", "split", "weight_sha256", "dataset_commit", "subset_sha256",
                  "labels_sha256", "architecture"):
        assert replace(key, **{field: "changed"}).filename() != key.filename()
    assert replace(key, preprocess={"size": 192}).filename() != key.filename()


def test_macro_supported_only():
    m, matrix = classification_metrics([0, 0, 1], [0, 2, 0], 3)
    assert matrix.tolist() == [[1, 0, 1], [1, 0, 0], [0, 0, 0]]
    assert m["accuracy"] == pytest.approx(1/3)
    assert m["missing"] == [2]
    assert m["macro_precision"] == m["macro_recall"] == m["macro_f1"] == 0.25
    with pytest.raises(ValueError):
        classification_metrics([], [], 3)
