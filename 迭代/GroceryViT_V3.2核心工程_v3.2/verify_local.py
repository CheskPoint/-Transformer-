"""Local, read-only smoke check. Never reads test images."""

import csv
import json
import time
from pathlib import Path

import timm
import torch

from main import locked_model, read
from src.config import build, config
from src.data import sha
from src.model import aggregate
from src.views import Views


@torch.no_grad()
def verify():
    torch.set_num_threads(4)
    old = Path("../GroceryViT_V3")
    root = old / "runs/GLH-DINOv2-F42"
    model, ck, lock = locked_model(root, "cpu")
    meta = ck["meta"]
    cfg = config(
        "configs/V32-Base.json",
        weights=str(old / "weights/vit_small_patch14_dinov2.lvd142m.safetensors"),
    )
    assert cfg["weights_sha"] == ck["config"]["weights_sha"]
    sample = next((old / "smoke_data/train").rglob("*.jpg"))
    x = Views([(str(sample), 0, 0)], cfg)[0][0][None]
    a, b = model(x)
    params = {}
    for n in (224, 336, 518):
        cfg = config("configs/V32-Base.json", size=n)
        m = build(meta, cfg).eval()
        m.load_state_dict(ck["model"])
        v = Views([(str(sample), 0, 0)], cfg)[0][0][None]
        start = time.perf_counter()
        tokens = m.backbone.forward_features(v)
        params[n] = {
            "tokens": list(tokens.shape),
            "single_backbone_ms": 1000 * (time.perf_counter() - start),
        }
        if n == 518:
            f, c = m(v)
            torch.testing.assert_close(a, f)
            torch.testing.assert_close(b, c)
            p, q = m.probs(f, c, *lock["temperatures"])
            params["max_logit_delta"] = float((a - f).abs().max())
            params["max_parent_delta"] = float(
                (aggregate(p, m.parents, m.nc) - q).abs().max()
            )
    mapped = read(root / "manifest.json")
    from src.config import digest
    from src.features import cache_key

    assert digest(mapped) == ck["manifest"]
    key = cache_key(model, ck["config"], mapped["train"])
    sample_ids = [i for i, row in enumerate(mapped["train"]) if row[-1] == sha(sample)]
    params["legacy_sample_delta"] = None
    if sample_ids:
        path = old / "runs/feature_cache" / key / f"{sample_ids[0]}.pt"
        if path.exists():
            h = torch.load(path, map_location="cpu", weights_only=True)
            params["legacy_sample_delta"] = float((h - model.extract(x)[0]).abs().max())
    params["trainable"] = sum(v.numel() for v in model.parameters() if v.requires_grad)
    params["total"] = sum(v.numel() for v in model.parameters())
    hashes = {r[-1] for s in ("train", "val", "test") for r in mapped[s]}
    with (old / "web_v1/web.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    ws = [r["sha256"] for r in rows]
    audit = dict(
        n=len(rows),
        sources=len({r["source"] for r in rows}),
        entities=len({r["entity"] for r in rows}),
        batches=len({r["batch"] for r in rows}),
        classes=len({r["fine_id"] for r in rows}),
        mapping_errors=sum(
            meta["fine_names"][meta["fine_ids"].index(int(r["fine_id"]))]
            != r["true_label"]
            for r in rows
        ),
        duplicate_sha=len(ws) - len(set(ws)),
        official_overlap=len(set(ws) & hashes),
        sha_mismatch=sum(sha(old / "web_v1" / r["path"]) != r["sha256"] for r in rows),
    )
    print(
        json.dumps(
            dict(
                torch=str(torch.__version__),
                timm=timm.__version__,
                F42=sha(root / "best.pt"),
                smoke=params,
                web_metadata=audit,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    verify()
