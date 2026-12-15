import pytest
import torch
from src.retrieval import Bank
from src.model import aggregate
from src.risk import hierarchical_log, combined
from src.config import config
from src.utility2 import constraints, profiles, pareto

par = torch.tensor([0, 0, 1, 2, 2])
x = torch.eye(5)
q = torch.tensor([[0.5, 0.2, 0.3]])
p = torch.tensor([[0.3, 0.2, 0.2, 0.15, 0.15]])


@pytest.fixture
def bank():
    return Bank(x, torch.arange(5), par, list(range(5)), list(range(5)), ["train"] * 5)


@pytest.mark.parametrize("top", [0, 1, 2])
@pytest.mark.parametrize("w", ["uniform", "temperature", "cosine"])
def test_parent_votes(bank, top, w):
    ev = bank.conditional(x[:1], 20, w, coarse=q, top=top)
    assert ev["effective_k"].tolist() == [
        [2, 1 if not top else 0, 0 if top == 1 else 2]
    ]
    for a in (0, 0.1, 0.2, 0.3, 0.5, 1):
        z = hierarchical_log(p.log(), q.log(), par, ev["conditional"], a).exp()
        torch.testing.assert_close(aggregate(z, par, 3), q)
        torch.testing.assert_close(z.sum(1), torch.ones(1))
        torch.testing.assert_close(z[:, 2], p[:, 2])
        if top == 1:
            torch.testing.assert_close(z[:, 3:], p[:, 3:])
    empty = bank.conditional(x[:1] * 0, 5)
    torch.testing.assert_close(
        hierarchical_log(p.log(), q.log(), par, empty["conditional"], 1), p.log()
    )


def test_rank_and_gate(bank):
    ev = bank.conditional(x[:1], 1)
    assert ev["conditional"][0, 0] == 1
    cfg = config("configs/V32-HierFusion.json")
    out = dict(
        f=p.log(),
        c=q.log(),
        counts=torch.ones(1, dtype=torch.long),
        options=cfg,
        evidence=dict(ev, fine_dist=x[:1]),
    )
    f, c, *_ = combined(out, par, [1, 1])
    assert f[0, 0].item() == pytest.approx(0.34)
    torch.testing.assert_close(aggregate(f, par, 3), c)
    with pytest.raises(ValueError):
        bank.conditional(x, 0)
    with pytest.raises(ValueError):
        config("configs/V32-HierKNN.json", parent_top=-1)


def test_utility():
    cfg = config("configs/V32-Utility2.json")
    row = dict(
        tf=0.9,
        tc=0.4,
        coverage=0.97,
        wrong_rate=0.045,
        fine_n=90,
        coarse_n=90,
        fine_acc=0.96,
        coarse_acc=0.94,
        fine_ci95=[0.8, 1],
        coarse_ci95=[0.8, 1],
        fine_correct_coverage=0.5,
        coarse_correct_coverage=0.425,
    )
    assert not constraints(row, cfg)
    assert pareto([row, dict(row, wrong_rate=0.05)]) == [row]
    grids = profiles([row], cfg)
    assert (
        len(grids) == 24
        and any(not g["winners"] for g in grids)
        and any(g["winners"] for g in grids)
    )
    with pytest.raises(ValueError):
        constraints(dict(row, before_fold={}), cfg)
    assert all(not r["feasible"] for r in profiles([dict(row, coverage=0.1)], cfg))


def test_risk_alignment_and_ties():
    from stage2 import curve

    prob = torch.tensor([[0.6, 0.4], [0.1, 0.9], [0.6, 0.4]])
    target = torch.tensor([0, 1, 1])
    assert curve(prob, target) == pytest.approx([0.0, 0.25, 1 / 3])
