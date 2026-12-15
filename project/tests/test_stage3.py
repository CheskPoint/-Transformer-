import pytest
import torch
import torch.nn.functional as F
from torch import nn

import stage3 as s3
from src.losses import contrast, sibling, training_loss
from src.model import joint_log
from src.stage3 import NAMES, FineBranch, fit_head, settings, validate
from src.stage3_eval import paired

PAR = torch.tensor([0, 0, 1, 2, 2])
torch.set_num_threads(2)


@pytest.fixture
def toy():
    torch.manual_seed(200)
    model = nn.Module()
    model.register_buffer("parents", PAR.clone())
    model.backbone = nn.Linear(12, 16)
    model.coarse = nn.Linear(16, 3)
    model.requires_grad_(False).eval()

    def sample(n):
        h = model.backbone(torch.randn(n, 12))
        y = torch.arange(n) % 5
        c = F.one_hot(PAR[y], 3).float() * 2
        return h, c, y

    tr = sample(30)
    va = sample(15)
    return dict(
        train=tr,
        val=va,
        model=model,
        meta=dict(
            parents=PAR.tolist(),
            fine_names=list("ABCDE"),
            coarse_names=list("xyz"),
            fine_ids=list(range(5)),
        ),
        base=dict(paths=[f"image{i}" for i in range(15)], f=torch.randn(15, 5)),
        args=dict(
            x=tr[0],
            y=tr[2],
            parents=PAR,
            paths=list(range(30)),
            hashes=list(range(30)),
            splits=["train"] * 30,
        ),
        fixed=[2.0, 0.5],
        thresholds=[0.98, 0.4],
        prov=dict(manifest="toy", frozen_parameters=0),
    )


@pytest.mark.parametrize("name", NAMES)
def test_gradient_and_freeze(name, toy):
    cfg = settings(name)
    m = FineBranch(PAR, cfg, 16)
    h, _, y = toy["train"]
    model = toy["model"]
    c = model.coarse(h)
    initial = h.clone()
    stored = {k: v.clone() for k, v in model.state_dict().items()}
    before = m.fine.weight.detach().clone()
    linear = FineBranch(PAR, settings("Linear"), 16)
    torch.testing.assert_close(before.reshape(5, 16), linear.fine.weight)
    if m.projected:
        m.eval()
        assert (m.project(h) - h).norm() / h.norm() < 0.01
        assert torch.allclose(m.embedding(h).norm(dim=1), torch.ones(len(y)))
        m.train()
    z = m.embedding(h)
    f = m.fine(z)
    if name != "Linear":
        cos = F.normalize(z) @ F.normalize(m.fine.weight[:, 0]).T
        torch.testing.assert_close(f, cos * 32)
    loss, _ = training_loss(m, z, f, c, y, PAR[y], cfg)
    truth = F.nll_loss(joint_log(f, c, PAR), y) + 0.5 * F.cross_entropy(f, y)
    if cfg["sibling"]:
        truth = truth + 0.25 * sibling(cos, y, PAR, 0.2)
    torch.testing.assert_close(loss, truth)
    loss.backward()
    for p in m.parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0
    torch.optim.AdamW(m.parameters()).step()
    assert not torch.equal(before, m.fine.weight)
    assert all(p.grad is None for p in model.parameters())
    for k, v in model.state_dict().items():
        assert torch.equal(v, stored[k])
    assert torch.equal(model.coarse(h).softmax(1), c.softmax(1)) and torch.equal(
        initial, h
    )


def test_sibling_mask():
    a = torch.tensor(
        [[0.3, 0.5, 0.99, 0.99, 0.99], [0.5, 0.6, 0.8, 0.2, 0.7]], requires_grad=True
    )
    torch.testing.assert_close(
        sibling(a, torch.tensor([0, 2]), PAR, 0.2), torch.tensor(0.4)
    )
    loss = sibling(a, torch.tensor([2, 2]), PAR, 0.2)
    loss.backward()
    assert loss == 0 and not a.grad.any()
    x = torch.randn(5, 12, requires_grad=True)
    contrast(x, torch.arange(5), PAR).backward()
    assert not x.grad.any()


def test_paired():
    r = paired(
        torch.ones(10, dtype=torch.long),
        torch.zeros(10, dtype=torch.long),
        torch.zeros(10, dtype=torch.long),
    )
    assert r["net"] == 10 and r["mcnemar_p"] == pytest.approx(2 / 1024)
    assert r["ci_low"] == r["ci_high"] == 1


def test_exclusions():
    cfg = settings("Sibling")
    for k, v in dict(
        mix="image",
        fine_head="arc",
        pool="multi",
        rank=4,
        unfreeze=1,
        ema=0.99,
        supcon=0.1,
        cache=False,
    ).items():
        with pytest.raises(ValueError):
            validate(dict(cfg, **{k: v}), "Sibling")


def test_order_and_budget(toy):
    configs = s3.variant_configs(NAMES, 42)
    assert len(configs) == 5
    assert list(s3.variant_configs(["Sibling", "Linear", "Cosine"], 43)) == [
        "Linear",
        "Cosine",
        "Sibling",
    ]
    assert not torch.equal(
        FineBranch(PAR, settings("Linear", 43), 16).fine.weight,
        FineBranch(PAR, settings("Cosine", 42), 16).fine.weight[:, 0],
    )
    c = dict(configs["Projection"], epochs=3, warmup=1, batch=8)
    x, y = [FineBranch(PAR, c, 16) for _ in range(2)]
    a, b = (
        fit_head(x, toy["train"], toy["val"], c),
        fit_head(y, toy["train"], toy["val"], c),
    )
    assert a[1] == b[1]
    for k, v in x.state_dict().items():
        assert torch.equal(v, y.state_dict()[k])


def test_mock_workflow(tmp_path, toy, monkeypatch):
    root = tmp_path / "合成"
    cfg = {
        k: dict(v, epochs=1, warmup=0, batch=8)
        for k, v in s3.variant_configs(NAMES, 42).items()
    }
    s3.train_all(toy, root, cfg)
    rows = s3.read(root / "summary.json")
    assert len(rows) == 15
    assert len({r["coarse_accuracy"] for r in rows}) == 1
    src = root / "S3-Projection-Sibling"
    head, c, lock = s3.restore(toy, src)
    bank = s3.projected_bank(toy, head)
    torch.testing.assert_close(bank.x, head.embedding(toy["train"][0]))
    compare = tmp_path / "compare"
    s3.compare(toy, src, compare)
    assert len(s3.read(compare / "comparison.json")) == 6
    p = s3.load(src / "fixed/predictions.pt")
    torch.testing.assert_close(p["q"], (toy["val"][1].double() / 0.5).softmax(1))
    with pytest.raises(FileExistsError):
        s3.train_all(toy, root, cfg)
    import src.stage3_eval as ev

    def fail(*a, **kw):
        raise AssertionError("unexpected fitting")

    monkeypatch.setattr(ev, "temperatures", fail)
    monkeypatch.setattr(ev, "fit_rules", fail)
    path = tmp_path / "external"
    path.mkdir()
    out, _ = s3.out_data(head, *toy["val"], toy["base"]["paths"], toy["base"]["f"], c)
    rows, _ = ev.evaluate(
        path,
        toy["meta"],
        out,
        toy["fixed"],
        toy["thresholds"],
        None,
        locks=lock["rules"],
    )
    assert len(rows) == 3
    (src / "best_head.pt").write_bytes(b"bad")
    with pytest.raises(ValueError):
        s3.restore(toy, src)


def test_group_leakage(tmp_path, toy):
    from PIL import Image

    for i in range(2):
        Image.new("RGB", (10, 10), (i, 0, 0)).save(tmp_path / f"{i}.png")
    p = tmp_path / "extra.csv"
    rows = "path,split,fine_id,source,entity,batch,license,verified\n0.png,extra_val,0,me,apple1,b1,owned,yes\n1.png,extra_test,1,me,apple1,b2,owned,yes\n"
    p.write_text(rows)
    with pytest.raises(ValueError):
        s3.external_rows(p, "extra_val", toy["meta"], set())
    p.write_text(rows.replace("apple1,b2", "apple2,b2"))
    assert len(s3.external_rows(p, "extra_val", toy["meta"], set())) == 1
    with pytest.raises(ValueError):
        s3.external_rows(p, "extra_test", toy["meta"], {s3.sha(tmp_path / "0.png")})
