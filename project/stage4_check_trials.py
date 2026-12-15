"""Independently reconstruct selected probabilities from saved raw outputs and expert routes."""

import argparse
from pathlib import Path

import torch

from src.config import digest
from src.data import sha
from src.model import aggregate
from stage4_report import ROOT, collect, read, write


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def verify(records):
    torch.set_num_threads(2)
    meta = read(Path("../shared/archive/GroceryViT_V3.2_Core/runs32/Stage1_01/V32-Base/labels.json"))
    par = torch.tensor(meta["parents"])
    key = read(Path("runs32/Stage4_Acceptance/strict/acceptance.json"))["key"]
    results = []
    budgets = set()
    for row in records:
        if row["stage"] == "P0":
            continue
        mode = row["mode"]
        dest = Path(row["folder"])
        exp = row["stage"] == "P3"
        base = ROOT / str(row["seed"]) / row["reference"] if exp else dest
        cfg = read(base / "config.json")
        budgets.add(
            digest(
                {
                    k: v
                    for k, v in cfg.items()
                    if k not in ("seed", "local_pool", "sibling")
                }
            )
        )
        lock = read(dest / "locked.json")
        assert lock["head"] == sha(base / "best_head.pt")
        assert lock["cache"] == key and lock["config"] == digest(cfg)
        assert cfg["sibling"] == (0.25 if base.name.endswith("-Sibling") else 0)
        assert cfg["seed"] == row["seed"]
        ref = load(
            Path(f"runs32/Stage3_{row['seed']}/S3-Linear") / mode / "predictions.pt"
        )
        current = load(dest / mode / "predictions.pt")
        p, q, y = current["p"], current["q"], current["y"]
        assert (
            len(y) == 296
            and torch.equal(y, ref["y"])
            and torch.equal(par[y], current["z"])
        )
        assert int((p.argmax(1) == y).sum()) == round(296 * row["fine_accuracy"])
        assert int((q.argmax(1) == par[y]).sum()) == 282
        assert (
            int((p.argmax(1) != y).sum())
            == row["sibling_errors"] + row["cross_parent_errors"]
        )
        coarse = float((q - ref["q"]).abs().max())
        child = float((aggregate(p, par, q.size(1)) - q).abs().max())
        assert coarse < 1.0e-10 and child < 1.0e-10
        raw = load(base / "raw" / "predictions.pt")["p"]
        t = row["fine_temperature"]
        expected = torch.zeros_like(p)
        activated = {}
        if exp:
            name, alpha = dest.name.split("-")
            alpha = float(alpha)
            bundle = load(dest.parent / (name + "_route.pt"))
            active = bundle["routed"]
            groups = {"Melon", "Yoghurt"} if name in ("Both", "Uncertain") else {name}
            assert {meta["coarse_names"][j] for j in active} == groups
        for j, g in enumerate(meta["coarse_names"]):
            mask = par == j
            conditional = (raw[:, mask].log() / t).softmax(1)
            if exp and j in active:
                use, scores = active[j]
                vals = raw[:, mask] / raw[:, mask].sum(1, keepdim=True)
                best = vals.topk(2, 1).values
                if name == "Uncertain":
                    assert torch.equal(use, best[:, 0] - best[:, 1] <= bundle["gap"])
                else:
                    assert use.all()
                activated[g] = int(use.sum())
                cond = (scores.double() / t).softmax(1)
                conditional[use] = (1 - alpha) * conditional[use] + alpha * cond
            expected[:, mask] = q[:, j, None] * conditional
        err = float((expected - p).abs().max())
        assert err < 1e-9, (dest, err)
        route_diagnostics = {}
        if exp:
            for j, (use, scores) in active.items():
                g = meta["coarse_names"][j]
                same = par[y] == j
                route_diagnostics[g + "_in_family"] = int((same & use).sum())
                route_diagnostics[g + "_errors_reached"] = int(
                    (same & use & (raw.argmax(1) != y)).sum()
                )
                route_diagnostics[g + "_base_errors"] = int(
                    (same & (raw.argmax(1) != y)).sum()
                )
                route_diagnostics[g + "_conditional_nll"] = float(
                    -(p[same, y[same]] / q[same, j]).log().mean()
                )
        results.append(
            dict(
                seed=row["seed"],
                model=row["model"],
                mode=mode,
                n=len(y),
                max_q_diff=coarse,
                max_parent_diff=child,
                max_reconstruction_diff=err,
                **activated,
                **route_diagnostics,
            )
        )
    assert len(budgets) == 1
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    rows = verify(collect()[0])
    write(parser.parse_args().out, rows)
    print(
        len(rows),
        *[
            max(r[k] for r in rows)
            for k in ("max_q_diff", "max_parent_diff", "max_reconstruction_diff")
        ],
    )

