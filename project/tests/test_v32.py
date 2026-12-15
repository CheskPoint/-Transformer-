import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from test_v3 import CPU, META, synthetic
from test_v3 import tiny as tiny

from main import locked_model, run_policy
from src.adapters import adapter_state, load_adapter, merge
from src.config import build, config
from src.data import read_data
from src.features import Packed, cache_key
from src.losses import Cosine, arc, contrast, cutmix, sibling
from src.model import aggregate
from src.policy import decision, fit, fuse, search, selective
from src.pooling import MultiQueryAttentionPool
from src.retrieval import Bank, ood_metrics
from src.train import manifest, train
from src.views import Views

torch.set_num_threads(2)
P = torch.tensor([0, 0, 1])
M = SimpleNamespace(parents=P)


def cfg(**kw):
    return config(
        "configs/V32-Base.json",
        weights="",
        scratch=True,
        epochs=1,
        batch=2,
        min_support=1,
        **kw,
    )


def example(**kw):
    return dict(
        options=cfg(**kw),
        counts=torch.tensor([2, 1]),
        y=torch.tensor([0, 2]),
        z=torch.tensor([0, 1]),
        f=torch.tensor([[2000.0, -20, 1], [2.0, 3, 4], [1.0, 4, 0]]),
        c=torch.tensor([[3.0, 1], [4.0, 1], [3.0, 2]]),
    )


@pytest.mark.parametrize("method", ["weighted", "grid", "nll", "separate", "raw"])
@pytest.mark.parametrize("geo", [False, True])
def test_calibration(method, geo):
    out = example(geometric=geo)
    t = fit(out, M, method)
    assert min(t) > 0
    p, q, *_ = fuse(out, M, t)
    torch.testing.assert_close(p.sum(1), torch.ones(2, dtype=p.dtype))
    torch.testing.assert_close(aggregate(p, P, 2), q)
    if method != "separate":
        old = fuse(out, M, [1.0, 1.0])[0]
        assert p[0, 0] * p[1, 2] >= old[0, 0] * old[1, 2] - 1e-8


def test_utility_fold():
    c = cfg(utility=True, singleton=True)
    p = torch.tensor([[0.97, 0.02, 0.01], [0.19, 0.21, 0.60], [0.39, 0.37, 0.24]])
    v = (p, aggregate(p, P, 2), torch.ones(3), torch.ones(3), {})
    out = {"y": torch.tensor([0, 2, 0]), "z": torch.tensor([0, 1, 0])}
    r = selective(v, out, P, 0.9, 0.4, c)
    assert r["fine_n"] == 2 and r["before_fold"]["fine_correct_coverage"] == 1 / 3
    r, ok, table = search(v, out, P, c)
    assert ok and r["utility"] == pytest.approx(5 / 6)
    r, ok, _ = search(v, out, P, dict(c, min_support=5))
    assert not ok and r["reject_n"] == 3
    st = decision(
        (*v[:4], {"nearest": torch.ones(3)}), P, 0.9, 0.4, dict(c, ood={"nearest": 0.5})
    )[0]
    assert st.sum() == 0


@pytest.mark.parametrize("weight", ["uniform", "temperature", "cosine"])
def test_bank(weight):
    x = torch.eye(3).repeat_interleave(5, 0) + torch.randn(15, 3) * 0.01
    y = torch.arange(3).repeat_interleave(5)
    h = ["a", "a"] + list(range(13))
    with pytest.raises(ValueError):
        Bank(x, y, P, h, h, ["val"] * 15)
    b = Bank(x, y, P, h, h, ["train"] * 15, 2)
    assert len(b.fine[0]) == 6
    e = b.query(x[:2], 3, weight, exclude=h[:2])
    assert e["indices"].min() >= 2 and e["vote"][:, 0].min() > 0.99
    assert (e["nearest"] <= e["kth"]).all()
    out = example(branch="probability_fusion")
    out["evidence"] = e
    p, q, *_ = fuse(out, M, [1, 1])
    torch.testing.assert_close(aggregate(p, P, 2), q)
    with pytest.raises(ValueError):
        b.query(x, 16)
    assert ood_metrics()["auroc"] is None
    assert ood_metrics(torch.zeros(2), torch.ones(2))["auroc"] == 1.0


def test_gradients():
    h = torch.randn(3, 4, requires_grad=True)
    y = torch.arange(3)
    m = Cosine(4, 3, 32, 2)
    f = m(h)
    assert sibling(f[2:], y[2:], P, 0.1) == 0
    assert sibling(torch.zeros_like(f), y, P, 0.2) == pytest.approx(0.2)
    assert contrast(h, y, P) == 0
    loss = arc(f, y, 32, 0.2).sum() + contrast(h, torch.tensor([0, 0, 1]), P)
    loss.backward()
    assert m.weight.grad.isfinite().all() and h.grad.isfinite().all()
    a = (torch.eye(3) * 32).requires_grad_()
    arc(a, y, 32, 0.2).sum().backward()
    assert a.grad.isfinite().all()


def test_cutmix():
    y = torch.arange(3)
    x = torch.eye(3)[:, :, None, None].expand(-1, -1, 24, 24)
    a, t, z = cutmix(x, y, P, 2, 0.2)
    torch.testing.assert_close(a.mean((2, 3)), t)
    torch.testing.assert_close(z, aggregate(t, P, 2))


def test_pool(tmp_path):
    a = MultiQueryAttentionPool(12, 4, 3, True)
    x = torch.randn(2, 9, 12, requires_grad=True)
    mask = torch.zeros(2, 9, dtype=torch.bool)
    mask[:, 0] = True
    y = a(x, mask)
    assert y.shape == (2, 12)
    (y.sum() + a.diversity()).backward()
    assert not x.grad[:, 0].any()
    a.visualize(tmp_path / "maps.png")
    with pytest.raises(ValueError):
        a(x, ~torch.zeros_like(mask))


def test_pack(tiny, tmp_path):
    synthetic(tmp_path)
    meta, r = read_data(tmp_path)
    files = manifest(r, None)["train"]
    c = cfg(size=224, shard=2)
    model = build(meta, c).eval()
    ds = Views(r["train"], c)
    old = tmp_path / "legacy"
    old.mkdir()
    h = model.extract(ds.view(0, 0)[None])[0]
    torch.save(h, old / "0.pt")
    a = Packed(ds, model, tmp_path, c, files, old)
    torch.testing.assert_close(h, a[0][0])
    assert a.report["migrated"] == 1
    (a.root / "2.pt").write_bytes(b"bad")
    b = Packed(ds, model, tmp_path, c, files)
    assert b.report["computed"] == 1
    assert cache_key(model, dict(c, views=3), files) != a.root.name
    with pytest.raises(ValueError):
        Packed(ds, model, tmp_path, c, files[::-1])


@pytest.mark.parametrize(
    "options",
    [
        dict(branch="probability_fusion", k=2, ema=0.99),
        dict(pool="multi", half=True, aspect="letterbox", position=True, diversity=0.1),
        dict(views=3, fine_head="cosine", sibling=0.25),
        dict(mix="manifold"),
        dict(mix="cutmix", cache=False),
        dict(rank=4, cache=False),
        dict(fine_head="arc"),
        dict(bottleneck=12, supcon=0.1),
        dict(tta="adaptive_tta", trigger=1.0, geometric=True, calibration="weighted"),
    ],
)
def test_pipeline(tiny, tmp_path, options):
    synthetic(tmp_path)
    c = cfg(size=224, **options)
    run = tmp_path / "新 实验"
    train(tmp_path, None, run, c, CPU)
    model, ck, lock = locked_model(run, CPU)
    rows = read_data(tmp_path)[1]["val"]
    out, values, records, _ = run_policy(model, ck, lock, rows, CPU, 2)
    assert len(records) == 3 and out["performance"]["forwards"] == (
        9 if c["tta"] == "adaptive_tta" else 3
    )
    torch.testing.assert_close(aggregate(values[0], P, 2), values[1])
    if c["ema"]:
        locked_model(run / "ema", CPU)
        train(tmp_path, None, run, c, CPU, True)
        (run / "bank.pt").write_bytes(b"x")
        with pytest.raises(ValueError):
            locked_model(run, CPU)
    if c["rank"]:
        load_adapter(model, run / "adapter.pt")
        assert adapter_state(model)
        assert not model.backbone.blocks[0].attn.qkv.base.weight.requires_grad
        x = torch.randn(1, 3, 224, 224)
        a = model(x)[0]
        torch.testing.assert_close(merge(model)(x)[0], a, rtol=1e-4, atol=1e-5)


def test_resolution_lora_real():
    c = cfg(size=224, rank=4, cache=False)
    model = build(META, c)
    with torch.no_grad():
        for n in [224, 336, 518]:
            tokens = model.backbone.forward_features(torch.randn(1, 3, n, n))
            assert tokens.size(1) == (n // 14) ** 2 + model.prefix
    model(torch.randn(1, 3, 224, 224))[0].sum().backward()
    assert model.backbone.blocks[-1].attn.qkv.up.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "bad",
    [
        dict(rank=4),
        dict(mix="manifold", fine_head="arc"),
        dict(supcon=0.1),
        dict(size=225),
        dict(sibling=0.25),
        dict(mix="image"),
    ],
)
def test_invalid(bad):
    with pytest.raises(ValueError):
        cfg(**bad)


def test_oof(tiny, tmp_path):
    synthetic(tmp_path)
    with (tmp_path / "train.txt").open("a", encoding="utf8") as file:
        for i in range(15):
            Image.new("RGB", (24, 24), (72, i, 0)).save(tmp_path / f"a{i}.png")
            file.write(f"a{i}.png,{i % 3},{P[i % 3]}\n")
    run = tmp_path / "OOF"
    train(tmp_path, None, run, cfg(size=224, folds=2, bootstrap=2), CPU)
    out = torch.load(run / "val_logits.pt", weights_only=True)
    assert len(out["fold"].unique()) == 2
    train(
        tmp_path,
        None,
        tmp_path / "hard",
        cfg(size=224, hard=True, oof_run=str(run)),
        CPU,
    )
    assert len(json.loads((run / "bootstrap.json").read_text())) == 2


def test_cli_domain(tiny, tmp_path, monkeypatch):
    import sys

    import main

    synthetic(tmp_path)
    extra = tmp_path / "more.csv"
    with extra.open("w", encoding="utf8") as f:
        f.write("path,fine_id,split,source,entity,batch,true_label,license,verified\n")
        for i, k in enumerate(
            [
                "extra_train",
                "extra_val",
                "calibration",
                "unknown_val",
                "extra_test",
                "unknown_test",
            ]
        ):
            Image.new("RGB", (30, 24), (234, i, 0)).save(tmp_path / f"e{i}.png")
            label = "" if k.startswith("unknown") else "1"
            f.write(f"e{i}.png,{label},{k},camera,g{i},batch{i},object,owned,yes\n")
    run = tmp_path / "domain"
    train(
        tmp_path,
        extra,
        run,
        cfg(
            size=224, domain=True, cal_split="calibration", k=2, branch="evidence_gate"
        ),
        CPU,
    )
    args = [
        "main.py",
        "evaluate",
        "--data",
        str(tmp_path),
        "--extra",
        str(extra),
        "--run",
        str(run),
    ]
    for split in ["extra_val", "unknown_val", "extra_test", "unknown_test"]:
        monkeypatch.setattr(sys, "argv", args + ["--split", split])
        main.main()
    assert (
        json.loads((run / "unknown_test/metrics.json").read_text())["ood"]["auroc"]
        is not None
    )
    torch.set_num_threads(2)


def test_recalibrate(tiny, tmp_path, monkeypatch):
    import sys

    import main

    synthetic(tmp_path)
    run = tmp_path / "base"
    train(tmp_path, None, run, cfg(size=224), CPU)
    out = tmp_path / "policy"
    args = [
        "main.py",
        "calibrate",
        "--data",
        str(tmp_path),
        "--run",
        str(run),
        "--out",
        str(out),
        "--config",
    ]
    monkeypatch.setattr(sys, "argv", args + ["configs/V32-Base.json"])
    with pytest.raises(ValueError):
        main.main()
    monkeypatch.setattr(sys, "argv", args + ["configs/V32-Low.json"])
    main.main()
    locked_model(out, CPU)
    torch.set_num_threads(2)


def test_ema_resume_exact(tiny, tmp_path, monkeypatch):
    import src.train as engine

    synthetic(tmp_path)
    c = dict(cfg(size=224, ema=0.99, views=2), epochs=2)
    run = tmp_path / "恢复"
    orig = engine.train_epoch

    def stop(*args):
        if args[5] == 2:
            raise InterruptedError()
        return orig(*args)

    monkeypatch.setattr(engine, "train_epoch", stop)
    with pytest.raises(InterruptedError):
        train(tmp_path, None, run, c, CPU)
    monkeypatch.setattr(engine, "train_epoch", orig)
    train(tmp_path, None, run, c, CPU, True)
    train(tmp_path, None, tmp_path / "full", c, CPU)
    a, b = [
        torch.load(p / "last.pt", weights_only=True) for p in (run, tmp_path / "full")
    ]
    for key in ["ema", "model"]:
        for name, v in a[key].items():
            torch.testing.assert_close(v, b[key][name], rtol=0, atol=0)


def test_aspect_deterministic(tiny, tmp_path):
    synthetic(tmp_path)
    rows = read_data(tmp_path)[1]["train"]
    Image.new("RGB", (12, 40), (100, 40, 30)).save(rows[0][0])
    c = cfg(size=224, aspect="letterbox", views=4, flip_ids=[0])
    ds = Views(rows, c, True)
    assert ds[0][0].shape == (4, 224, 224)
    assert ds[0][0][3, :, 0].sum() == 0
    for i in range(4):
        torch.testing.assert_close(ds.view(0, i), Views(rows, c).view(0, i))
    assert not torch.equal(ds.view(0, 0), ds.view(0, 1))


def test_gate_conflict():
    from src.inference import trigger

    c = cfg(branch="evidence_gate", triggers=["conflict"])
    p = torch.tensor([[0.9, 0.05, 0.05]])
    q = aggregate(p, P, 2)
    ev = {
        "vote": torch.tensor([[0.0, 1.0, 0.0]]),
        "coarse_vote": q,
        "prototype": torch.tensor([0.1]),
    }
    assert trigger(p, q, P, ev, c)
    v = (p, q, torch.ones(1), torch.ones(1), ev)
    assert decision(v, P, 0.5, 0.5, c)[0].item() == 1
    assert decision(v, P, 0.5, 0.5, dict(c, conflict="reject"))[0].item() == 0
