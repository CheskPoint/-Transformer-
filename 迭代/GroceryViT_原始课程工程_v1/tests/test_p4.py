from pathlib import Path

import pytest
import torch

from src.dataset import load_audited_manifest
from src.feature_cache import cache_key
from src.formal import best, order, paired_state
from src.models import GroceryClassifier


def test_earliest_best():
    assert best([dict(epoch=i, val_accuracy=x) for i,x in enumerate([0, .5, .5, .25], 1)]) == 2


def test_epoch_permutation():
    ids = order(2640, 42, 1)
    assert sorted(ids) == list(range(2640))
    assert ids == order(2640, 42, 1) != order(2640, 42, 2)
    assert ids != order(2640, 43, 1)


def test_pair():
    torch.set_num_threads(8)
    audit, labels = load_audited_manifest(Path("results/audit/official-v2"))
    a,b = [GroceryClassifier(k, labels, Path("data/weights"), 42) for k in ("M4","M5")]
    assert paired_state(a) == paired_state(b)
    assert a.coarse_head is not None and b.coarse_head is None
    assert len(b.optim_groups()) == 2
    assert len(paired_state(b)["trainable"]) == 14
    for net in (a,b):
        assert net.backbone.blocks[-1].training and net.backbone.norm.training
        assert not net.backbone.blocks[-2].training
        with pytest.raises(ValueError):
            cache_key(net.eval(), audit, "train", torch.device("cpu"))
