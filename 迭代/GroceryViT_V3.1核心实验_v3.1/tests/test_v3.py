import csv

import pytest
import timm
import torch
from PIL import Image
from torch.nn import functional as F

from main import locked_model, run_policy
from src.config import BASE, build, config
from src.data import COLS, Images, read_data, transform
from src.features import Cached, cache_key
from src.model import MODELS, Grocery, aggregate
from src.policy import decision, fit, fuse, infer, search, wilson
from src.train import depth, mixup, optimizer, train

torch.set_num_threads(2)
PAR = [0, 0, 1]
META = {"parents": PAR, "coarse_ids": [0, 1]}
CPU = torch.device("cpu")


@pytest.fixture
def tiny(monkeypatch):
    from timm.models.vision_transformer import VisionTransformer

    def make(*args, **kwargs):
        return VisionTransformer(
            img_size=224,
            patch_size=56,
            embed_dim=24,
            depth=2,
            num_heads=3,
            num_classes=0,
            reg_tokens=2,
        )

    monkeypatch.setattr(timm, "create_model", make)
    return make


@pytest.mark.parametrize("arch", list(MODELS))
def test_real_backbones_offline(arch):
    cfg = config(arch=arch, unfreeze=0, scratch=True, pool="mean")
    m = build(META, cfg, True).eval()
    x = torch.randn(1, 3, *cfg["spec"]["size"])
    with torch.no_grad():
        h = m.extract(x)
        assert h.size(1) == 2 * m.backbone.num_features
        assert m.prefix == m.backbone.num_prefix_tokens
        assert torch.isfinite(m.classify(h)[0]).all()
        if arch == "deit":
            assert h.shape == (1, 384)
            v2 = Grocery("deit", "hier", PAR, 2, 0, False)
            torch.testing.assert_close(v2.extract(x), v2.backbone(x))
            f, c = v2(x)
            y = torch.tensor([0])
            p, _ = v2.probs(f, c)
            torch.testing.assert_close(
                v2.loss(f, c, y, y), -p[0, 0].log() + 0.5 * F.cross_entropy(f, y)
            )


@pytest.mark.parametrize("pool", ["cls", "mean", "attention"])
def test_tokens(tiny, pool):
    m = Grocery("deit", "hier", PAR, 2, 1, False, pool, 12)
    x = torch.randn(2, 3, 224, 224)
    h = m.extract(x)
    if pool == "mean":
        t = m.backbone.forward_features(x)
        torch.testing.assert_close(h[:, 24:], t[:, 3:].mean(1))
    f, _c = m.classify(h)
    f.sum().backward()
    if pool == "attention":
        assert m.attention.weight.grad.abs().sum() > 0
    assert m.reduce.weight.grad is not None
    assert m.backbone.blocks[1].attn.qkv.weight.grad is not None
    assert m.backbone.blocks[0].attn.qkv.weight.grad is None


@pytest.mark.parametrize("mode", ["hier", "dual", "single", "flat"])
def test_losses(tiny, mode):
    m = Grocery("deit", mode, PAR, 2, 0, False, smooth=0.05)
    f = torch.tensor([[1e5, -1e5, 0.0], [0.0, 0.0, 1.0]], requires_grad=True)
    c = (
        torch.tensor([[-1e5, 1e5], [1.0, 2.0]], requires_grad=True)
        if m.coarse
        else None
    )
    y = torch.tensor([1, 2])
    z = m.parents[y]
    _, soft, coarse = mixup(torch.randn(2, 4), y, m.parents, m.nc, 0.2)
    torch.testing.assert_close(aggregate(soft, m.parents, 2), coarse)
    loss = m.loss(f, c, y, z) + m.loss(f, c, soft, coarse)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(f.grad).all()
    if mode == "hier":
        assert loss > 1e5 and f.grad[0, 1] < 0
        f = torch.randn(2, 3)
        c = torch.randn(2, 2)
        expected = -(soft * m.probs(f, c)[0].log()).sum(
            1
        ).mean() + 0.5 * F.cross_entropy(f, soft, label_smoothing=0.05)
        torch.testing.assert_close(m.loss(f, c, soft, coarse), expected)


def test_depth(tiny):
    cfg = config(progressive=True, warmup=2)
    m = build(META, cfg)
    opt, _sch = optimizer(m, cfg)
    assert len(opt.param_groups) == 2 and opt.param_groups[0]["lr"] == 0.0005
    for epoch, n in [(1, 0), (3, 1), (7, 2)]:
        m.set_depth(depth(cfg, epoch))
        m.train()
        assert (
            not m.backbone.training and sum(b.training for b in m.backbone.blocks) == n
        )
        assert m.backbone.norm.training == bool(n)
        m.eval()
        assert not any(b.training for b in m.backbone.blocks)


def test_cache(tiny, tmp_path):
    cfg = config(pool="attention", cache=True, unfreeze=0, augment="none")
    m = build(META, cfg)
    p = tmp_path / "一 张.png"
    Image.new("L", (12, 21), 90).save(p)
    ds = Images([(str(p), 0, 0)], transform())
    cache = Cached(ds, m, tmp_path, cfg, ["a"])
    h = cache[0][0]
    torch.testing.assert_close(h, m.extract(ds[0][0][None])[0])
    p.unlink()
    m.classify(cache[0][0][None])[0].sum().backward()
    assert m.attention.weight.grad is not None
    key = cache.root.name
    assert cache_key(m, cfg, ["b"]) != key
    assert cache_key(m, dict(cfg, spec={}), ["a"]) != key
    with torch.no_grad():
        next(m.backbone.parameters()).add_(1.0)
    assert cache_key(m, cfg, ["a"]) != key
    with pytest.raises(ValueError):
        config(cache=True)


@pytest.mark.parametrize(
    "tta,count", [("single_view", 2), ("fixed_tta", 8), ("adaptive_tta", 4)]
)
def test_views(tiny, tta, count):
    cfg = config(tta=tta, tta_flip=tta == "fixed_tta", trigger=0.8, min_support=1)
    m = build(META, cfg)

    def forward(x):
        v = x[:, 0, 0, 0] * 10
        return torch.stack([v, -v, -v], 1), torch.stack([v, -v], 1)

    m.forward = forward
    x = torch.ones(2, 3, 24, 24)
    x[1] = 0
    out = infer(
        m, [(x, torch.tensor([0, 2]), torch.tensor([0, 1]), ["a", "b"])], CPU, cfg
    )
    assert out["performance"]["forwards"] == count
    for method in ("raw", "grid", "nll"):
        t = fit(out, m, method)
        values = fuse(out, m, t)
        torch.testing.assert_close(aggregate(values[0], m.parents, 2), values[1])
        assert min(t) > 0
    r, ok, _ = search(values, out, m.parents, config())
    assert not ok and r["reject_n"] == 2


def test_thresholds():
    cfg = config(margin=0.1, agreement=0.7)
    p = torch.tensor([[0.95, 0.04, 0.01], [0.48, 0.47, 0.05], [0.2, 0.4, 0.4]]).repeat(
        31, 1
    )
    par = torch.tensor(PAR)
    values = (
        p,
        aggregate(p, par, 2),
        torch.ones(93),
        torch.tensor([1.0, 1.0, 0.4]).repeat(31),
    )
    out = {
        "y": torch.zeros(93, dtype=torch.long),
        "z": torch.zeros(93, dtype=torch.long),
    }
    r, ok, _ = search(values, out, par, cfg)
    assert ok and r["fine_n"] == 31 and r["coarse_n"] == 31 and r["reject_n"] == 31
    assert wilson(1, 31)[0] > 0.8
    assert decision(values, par, 0.5, 0.5, dict(cfg, entropy=0))[0].sum() == 0


def synthetic(root):
    with (root / "classes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i, c in enumerate(PAR):
            w.writerow([i, "f" + str(i), c, "c" + str(c)])
    for j, split in enumerate(["train", "val", "test"]):
        with (root / (split + ".txt")).open("w", encoding="utf8") as f:
            for i, c in enumerate(PAR):
                name = f"图 像{j}{i}.png"
                Image.new("RGB", (24, 24), (j * 35, i * 45, 10)).save(root / name)
                f.write(f"{name},{i},{c}\n")


def test_data(tmp_path):
    synthetic(tmp_path)
    extra = tmp_path / "实拍.csv"
    for i in range(2):
        Image.new("L", (23, 24), i).save(tmp_path / f"{i}.png")

    def read(entity, batch):
        extra.write_text(
            "path,fine_id,split,source,entity,batch,true_label\n0.png,0,extra_train,s,e,b,a\n"
            + f"1.png,,unknown_test,s,{entity},{batch},toy\n",
            encoding="utf8",
        )
        return read_data(tmp_path, extra, True)[1]

    assert read("f", "c")["unknown_test"][0][1] == -1
    with pytest.raises(ValueError):
        read("e", "c")
    with pytest.raises(ValueError):
        read("f", "b")
    (tmp_path / "1.png").write_bytes((tmp_path / "0.png").read_bytes())
    with pytest.raises(ValueError):
        read("f", "c")


def test_resume_exact(tiny, tmp_path, monkeypatch):
    import src.train as engine

    synthetic(tmp_path)
    cfg = config(
        scratch=True,
        epochs=3,
        batch=2,
        progressive=True,
        stages=[2, 3],
        warmup=1,
        pool="attention",
        dropout=0.1,
        hard=True,
        augment="moderate",
        calibration="nll",
    )
    run = tmp_path / "resume"
    orig = engine.train_epoch

    def stop(*args):
        if args[-2] == 2:
            raise InterruptedError()
        return orig(*args)

    monkeypatch.setattr(engine, "train_epoch", stop)
    with pytest.raises(InterruptedError):
        train(tmp_path, None, run, cfg, CPU)
    monkeypatch.setattr(engine, "train_epoch", orig)
    with pytest.raises(ValueError):
        train(tmp_path, None, run, dict(cfg, seed=43), CPU, True)
    train(tmp_path, None, run, cfg, CPU, True)
    train(tmp_path, None, tmp_path / "full", cfg, CPU)
    ck, ref = [
        torch.load(root / "last.pt", weights_only=True)
        for root in (run, tmp_path / "full")
    ]
    for k, v in ck["model"].items():
        torch.testing.assert_close(v, ref["model"][k], rtol=0, atol=0)
    assert ck["scheduler"] == ref["scheduler"] and ck["optimizer"]["state"]
    assert max(ck["weights"]) <= cfg["cap"]
    m, ck, lock = locked_model(run, CPU)
    rows = read_data(tmp_path)[1]["val"]
    assert len(run_policy(m, ck, lock, rows, CPU, 2)[2]) == 3
    (run / "config.json").write_text("{}")
    with pytest.raises(ValueError):
        locked_model(run, CPU)


def test_all_configs():
    for path in BASE.parent.glob("*.json"):
        config(path)
    with pytest.raises(ValueError):
        build(META, config(arch="dinov2"), True)


def test_local_deit(tmp_path):
    # Exercise the actual timm weight loader without downloading any weights.
    original = timm.create_model(MODELS["deit"], pretrained=False)
    path = tmp_path / "模型 权重.pth"
    torch.save(original.state_dict(), path)
    m = build(META, config(weights=str(path)), True)
    torch.testing.assert_close(m.backbone.cls_token, original.cls_token)
    torch.testing.assert_close(
        m.backbone.blocks[1].attn.qkv.weight, original.blocks[1].attn.qkv.weight
    )


def test_cli(tiny, tmp_path, monkeypatch, capsys):
    import json
    import sys

    from main import main

    synthetic(tmp_path)
    run = tmp_path / "a"
    out = tmp_path / "g"

    def cli(*args):
        monkeypatch.setattr(
            sys,
            "argv",
            ["main.py", "--device", "cpu", "--threads", "2", *map(str, args)],
        )
        main()
        return capsys.readouterr().out

    assert json.loads(cli("audit", "--data", tmp_path))["fine"] == 3
    cli(
        "train",
        "--data",
        tmp_path,
        "--out",
        run,
        "--epochs",
        1,
        "--scratch",
        "--mixup",
        0.2,
    )
    cli(
        "calibrate",
        "--data",
        tmp_path,
        "--run",
        run,
        "--out",
        out,
        "--tta",
        "adaptive_tta",
        "--calibration",
        "nll",
    )
    assert locked_model(run, CPU)[2]["policy"] == "single_view"
    assert locked_model(out, CPU)[2]["policy"] == "adaptive_tta"
    assert (
        json.loads(cli("predict", "--image", tmp_path / "图 像10.png", "--run", out))[
            "state"
        ]
        == "reject"
    )
    extra = tmp_path / "extra.csv"
    Image.new("L", (12, 12), 4).save(tmp_path / "x.png")
    Image.new("L", (12, 12), 9).save(tmp_path / "y.png")
    extra.write_text(
        "path,fine_id,split,source,entity,batch,true_label\nx.png,,unknown_test,s,e,b,item\ny.png,1,extra_val,s,f,c,fruit\n"
    )
    for split in ("unknown_test", "extra_val"):
        cli(
            "evaluate",
            "--run",
            out,
            "--data",
            tmp_path,
            "--extra",
            extra,
            "--split",
            split,
        )
        r = json.loads((out / split / "metrics.json").read_text())
        if split == "unknown_test":
            assert r["false_accept_rate"] == 0 and "calibrated" not in r
        else:
            assert "top3" in r["calibrated"]["fine"]


def test_repro_floor_and_mapping(tiny):
    v2 = build(META, config(BASE))
    v3 = build(META, config(BASE.parent / "V3-A.json"))
    f = torch.tensor([[100.0, -100.0, 0.0]])
    c = torch.tensor([[100.0, 0.0]])
    y = torch.tensor([1])
    z = torch.tensor([0])
    expected = -v2.probs(f, c)[0][0, 1].clamp_min(1e-12).log() + 0.5 * F.cross_entropy(
        f, y
    )
    torch.testing.assert_close(v2.loss(f, c, y, z), expected)
    assert v3.loss(f, c, y, z) > v2.loss(f, c, y, z)
    p = torch.tensor([[0.3, 0.3, 0.4]])
    q = aggregate(p, v3.parents, 2)
    state, *_ = decision(
        (p, q, torch.ones(1), torch.ones(1)), v3.parents, 0.3, 0.5, config()
    )
    assert state.item() == 1


def test_exif(tmp_path):
    path = tmp_path / "rotated.jpg"
    img = Image.new("L", (24, 32), 100)
    exif = img.getexif()
    exif[274] = 6
    img.save(path, exif=exif)
    x = Images([(str(path), 0, 0)], lambda im: (im.size, im.mode))[0][0]
    assert x == ((32, 24), "RGB")
