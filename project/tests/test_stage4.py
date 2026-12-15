import pytest
import torch

from src.data import dump
from src.losses import training_loss
from src.spatial import Shards, pack, write_shard
from src.stage3 import FineBranch
from stage4_low import plans


def test_pack(tmp_path):
    t = torch.randn(2, 38, 8)
    a = pack(t, 3, (5, 7))
    assert a["region2"].shape == (2, 40) and a["region3"].shape == (2, 80)
    torch.testing.assert_close(a["mean"][:, 8:], t[:, 3:].mean(1))
    t[:, 1:3] = 100
    torch.testing.assert_close(a["region2"], pack(t, 3, (5, 7))["region2"])
    with pytest.raises(ValueError):
        pack(t, 1, (5, 7))
    with pytest.raises(AssertionError):
        pack(t * 1e6, 3, (5, 7))
    dump(
        tmp_path / "key.json",
        {"shard": 2, "indices": [0, 1], "dim": 8, "keep": True, "grid": [5, 7]},
    )
    p = tmp_path / "0.pt"
    write_shard(p, dict(a, start=0))
    s = Shards(tmp_path)
    torch.testing.assert_close(
        s.get(torch.tensor([1, 0]), "region2"), a["region2"].flip(0)
    )
    del s
    p.write_bytes(b"bad")
    with pytest.raises(ValueError):
        Shards(tmp_path)


def test_arc():
    c = plans(42)["ArcFace"]
    m = FineBranch(torch.tensor([0, 0, 1]), c, 8)
    assert m.fine.weight.shape == (3, 2, 8)
    x = torch.randn(6, 8)
    y = torch.arange(3).repeat(2)
    f = m(x)
    loss, _ = training_loss(m, x, f, torch.randn(6, 2), y, m.parents[y], c)
    loss.backward()
    assert m.fine.weight.grad.norm() > 0
    torch.testing.assert_close(f, m.eval()(x))


from pathlib import Path

import stage3 as s
from src.local_pool import LocalHead, mix_loss, route, train_expert
from src.local_stage import CONFIG, inputs
from src.model import aggregate, joint_log
from src.risk import combined, temperatures


def test_spatial_gradients():
    root = Path("runs32/Stage4_sample8")
    if not root.exists():
        pytest.skip("run stage4.py sample")
    torch.set_num_threads(4)
    cache = Shards(root)
    meta = s.read(s.BASE / "labels.json")
    par = torch.tensor(meta["parents"])
    train = torch.arange(4)
    labels = torch.tensor([meta["fine_ids"].index(i) for i in (11, 13, 53, 57)])
    coarse = torch.randn(4, len(meta["coarse_names"]))
    for file in sorted(CONFIG.glob("S4-*.json")):
        options = s.read(file)
        if "local_pool" not in options:
            continue
        cfg = dict(s.settings("Projection"), **options)
        model = LocalHead(par, cfg, cache)
        z = model.embedding(train)
        assert z.shape == (4, 768)
        if cfg["local_mix"]:
            loss = mix_loss(model, z, coarse, labels, cfg["local_mix"])
        else:
            loss, _ = training_loss(
                model, z, model.fine(z), coarse, labels, par[labels], cfg
            )
        loss.backward()
        for name, p in model.named_parameters():
            assert (
                p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0
            ), name
        assert coarse.grad is None
        print(file.stem, sum(p.numel() for p in model.parameters()))
    raw = cache.get(torch.arange(8), "patches").float()
    cls = cache.get(torch.arange(8), "cls")
    repacked = pack(torch.cat((cls[:, None], raw), 1), 1, (37, 37), keep=False)
    for k in ("mean", "region2", "region3"):
        diff = (repacked[k] - cache.get(torch.arange(8), k)).abs().max()
        print(k, float(diff))
        assert diff < 0.01


def test_experts():
    torch.manual_seed(42)
    par = torch.tensor([0, 1, 0, 1, 2])
    y = torch.tensor([0, 1, 2, 3, 4])
    z = torch.randn(5, 6, requires_grad=True)
    opts = {"lr": 0.01, "decay": 0.001, "epochs": 2}
    torch.manual_seed(1)
    model = train_expert(z, y, par, 0, opts)
    changed = z.detach().clone()
    changed[par[y] != 0] = 999
    torch.manual_seed(1)
    other = train_expert(changed, y, par, 0, opts)
    torch.testing.assert_close(model.weight, other.weight)
    assert z.grad is None
    f = torch.randn(5, 5)
    f[0, 0] = 100
    f[1, 0] = f[1, 2]
    c = torch.randn(5, 3)
    data = {
        "f": f,
        "c": c,
        "y": y,
        "z": par[y],
        "counts": torch.ones_like(y),
        "options": {"branch": "classifier_only"},
    }
    for gap in (None, 0.2):
        models = {0: model}
        if gap is None:
            models[1] = train_expert(z, y, par, 1, opts)
        routed = route(z, f, par, models, gap)
        use, scores = routed[0]
        assert use[1] and (gap is None or not use[0])
        for a in (0.25, 0.5, 1.0):
            out = dict(data, local_experts={"routed": routed, "alpha": a})
            for t in ([1, 1], [1.2, 0.85], temperatures(out, par, "grid")):
                p, q = combined(out, par, t)[:2]
                ref = joint_log(f.double(), c.double(), par, *t).exp()
                torch.testing.assert_close(aggregate(p, par, 3), q)
                torch.testing.assert_close(q, (c.double() / t[1]).softmax(1))
                torch.testing.assert_close(p[:, 4], ref[:, 4])
                torch.testing.assert_close(p[~use][:, par == 0], ref[~use][:, par == 0])
                expected = (1 - a) * ref[use][:, par == 0] + a * q[use, 0, None] * (
                    scores.double() / t[0]
                ).softmax(1)
                torch.testing.assert_close(p[use][:, par == 0], expected)


def test_reject_subset():
    class Cache:
        def __init__(self):
            self.key = {"schema": 1, "indices": [["train", 0]]}

    class Model:
        dim = 384
        prefix = 1

    ctx = {
        "train": (None, None, [1]),
        "val": (None, None, [2]),
        "model": Model(),
        "prov": {"manifest": "", "train_cache": "", "val_cache": ""},
    }
    with pytest.raises(ValueError, match="indices"):
        inputs(ctx, Cache())


def test_local_pipeline(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from torch import nn

    from src.local_stage import run

    torch.set_num_threads(2)
    torch.manual_seed(42)
    par = torch.tensor([0, 1, 2, 1, 0])
    m = nn.Module()
    m.parents = par
    m.dim = 8
    m.prefix = 1
    cache = tmp_path / "cache"
    cache.mkdir()
    n = 30
    indices = [[part, i] for part in ("train", "val") for i in range(n)]
    dump(
        cache / "key.json",
        {
            "indices": indices,
            "weight": s.HASH,
            "manifest": "toy",
            "schema": 1,
            "aspect": "resize",
            "dim": 8,
            "prefix": 1,
            "train_key": "a",
            "val_key": "b",
            "keep": True,
            "grid": [4, 4],
            "shard": 60,
        },
    )
    write_shard(cache / "0.pt", dict(pack(torch.randn(60, 17, 8), 1, (4, 4)), start=0))
    y = torch.arange(n) % 5
    c = torch.nn.functional.one_hot(par[y], 3).float() * 2
    data = (None, c, y)
    ctx = {
        "model": m,
        "train": data,
        "val": data,
        "meta": {
            "parents": par.tolist(),
            "fine_names": list("ABCDE"),
            "coarse_names": ["Melon", "Yoghurt", "other"],
            "fine_ids": list(range(5)),
        },
        "base": {"paths": [str(i) for i in range(n)], "f": torch.randn(n, 5)},
        "fixed": [2.0, 0.5],
        "thresholds": [0.98, 0.4],
        "prov": {
            "manifest": "toy",
            "frozen_parameters": 0,
            "train_cache": "a",
            "val_cache": "b",
        },
    }
    original = torch.load

    def load(path, *args, **kwargs):
        if "S3-Linear" in path.parts:
            return {"y": y, "z": par[y], "p": ctx["base"]["f"].softmax(1)}
        return original(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", load)
    a = SimpleNamespace(
        cache=cache,
        out=tmp_path / "fit",
        action="fit",
        seed=42,
        variant="Region2",
        base=None,
    )
    run(ctx, a, None, None)
    a.base = a.out
    a.out = tmp_path / "exp"
    a.action = "experts"
    run(ctx, a, None, None)
    assert len(list(a.out.glob("*/results.json"))) == 12
    for path in a.out.glob("*/*/predictions.pt"):
        pred = s.load(path)
        ref = s.load(a.base / path.parent.name / "predictions.pt")
        torch.testing.assert_close(pred["q"], ref["q"])
        assert len(pred["p"]) == n


def test_domain(tmp_path):
    import shutil

    from stage4_domain import domain_rows

    images = Path("../shared/archive/GroceryStoreDataset-master/dataset")
    with (images / "train.txt").open() as f:
        for i in (0, 1):
            shutil.copyfile(images / next(f).split(",")[0], tmp_path / f"{i}.jpg")
    path = tmp_path / "data.csv"
    header = Path("extra_v32.csv").read_text(encoding="utf-8-sig").strip()

    def check(source="camera", entity="b", batch="2", label=""):
        path.write_text(
            header
            + "\n0.jpg,0,calibration,camera,a,1,,,\n"
            + f"1.jpg,{label},unknown_val,{source},{entity},{batch},other,,\n"
        )
        return domain_rows(
            path, {"fine_ids": [0], "parents": [0]}, {"train": [], "val": []}
        )

    assert check()["unknown_val"][0][1:] == (-1, -1)
    for opts in (
        {"entity": "a"},
        {"batch": "1"},
        {"source": "web_v1"},
        {"label": "1"},
    ):
        with pytest.raises(ValueError):
            check(**opts)

