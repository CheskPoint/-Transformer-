from dataclasses import replace

import pytest
import torch
from torch.nn.functional import cross_entropy

from src.feature_cache import CacheKey, load_features, save_features
from src.hierarchy import class_probabilities, constrained_scores, graded_prediction
from src.losses import classification_loss
from src.models import ClassifierOutput


def test_raw_logit_joint_ce_and_independent_fine_gradient():
    fine = torch.tensor([[3., 1., -1.]], requires_grad=True)
    coarse = torch.tensor([[1., 2.]], requires_grad=True)
    out = ClassifierOutput(fine, coarse)
    f, c = torch.tensor([0]), torch.tensor([1])
    total, parts = classification_loss(out, f, c, 0.5)
    single, only = classification_loss(ClassifierOutput(fine), f, c, 0.5)
    torch.testing.assert_close(parts["fine_ce"], cross_entropy(fine, f))
    torch.testing.assert_close(parts["coarse_ce"], cross_entropy(coarse, c))
    torch.testing.assert_close(total, single + 0.5 * parts["coarse_ce"])
    assert list(only) == ["fine_ce"]
    single_fine_grad, = torch.autograd.grad(single, fine)
    joint_fine_grad, joint_coarse_grad = torch.autograd.grad(total, (fine, coarse))
    torch.testing.assert_close(single_fine_grad, joint_fine_grad, atol=0, rtol=0)
    assert torch.count_nonzero(joint_coarse_grad) > 0


def test_class_probabilities_use_parent_sums_or_coarse_head():
    parents = torch.tensor([0, 1, 0])
    fine, aggregated = class_probabilities(ClassifierOutput(torch.zeros((1, 3))), parents, 2)
    torch.testing.assert_close(aggregated, torch.tensor([[2 / 3, 1 / 3]]))
    _, independent = class_probabilities(ClassifierOutput(torch.zeros((1, 3)), torch.zeros((1, 2))), parents, 2)
    torch.testing.assert_close(independent, torch.tensor([[0.5, 0.5]]))
    torch.testing.assert_close(constrained_scores(fine, aggregated, parents), torch.tensor([[0.4, 0.2, 0.4]]))


def test_graded_rule_includes_threshold_equalities_and_rejects_conflicts():
    fine = torch.tensor([[0.125, 0.125, 0.75], [0.125, 0.125, 0.75], [0.125, 0.125, 0.75], [0.5, 0.25, 0.25]])
    coarse = torch.tensor([[0.75, 0.25], [0.25, 0.75], [0.5, 0.5], [0.75, 0.25]])
    graded = graded_prediction(fine, coarse, torch.tensor([0, 1, 0]), 0.75, 0.75)
    assert graded["emit_fine"].tolist() == [True, False, False, False]
    assert graded["emit_coarse_only"].tolist() == [False, True, False, True]
    assert graded["reject"].tolist() == [False, False, True, False]


def test_cache_round_trip_rejects_misaligned_samples_or_labels(tmp_path):
    key = CacheKey("test_manifest", "train", "deit_tiny", "test_weight", {"size": (224, 224)}, 3, "cpu")
    records = [{"sample_id": "a", "fine_idx": 0, "coarse_idx": 1},
               {"sample_id": "b", "fine_idx": 2, "coarse_idx": 0}]
    features = torch.arange(6, dtype=torch.float32).view(2, 3)
    fine, coarse = torch.tensor([0, 2]), torch.tensor([1, 0])
    path = save_features(tmp_path, key, records, features, ["a", "b"], fine, coarse)
    assert path.name != replace(key, manifest_sha256="different").filename()
    torch.testing.assert_close(load_features(tmp_path, key, records)["features"], features, atol=0, rtol=0)
    with pytest.raises(ValueError, match="sample order"):
        load_features(tmp_path, key, list(reversed(records)))
    with pytest.raises(ValueError, match="labels"):
        save_features(tmp_path, key, records, features, ["a", "b"], fine, coarse.flip(0))
    torch.testing.assert_close(load_features(tmp_path, key, records)["features"], features, atol=0, rtol=0)
