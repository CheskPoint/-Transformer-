"""Offline Stage 2. Read-only F42, Stage 1 logits, old feature caches, official val only."""

import time

START = time.perf_counter()
import argparse
import csv
import json
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from main import locked_model, read
from src.config import config, digest
from src.data import dump, sha
from src.features import cache_key
from src.model import aggregate
from src.policy import decision, fit, fuse, report, search, selective
from src.retrieval import Bank
from src.risk import frontier, rank
from src.utility2 import constraints, pareto, profiles

F42 = Path("../shared/archive/GroceryViT_V3/runs/GLH-DINOv2-F42")
BASE = Path("../shared/archive/GroceryViT_V3.2_Core/runs32/Stage1_01/V32-Base")
HASH = "51977329c3f5c38528e5bb81b90750d0b21294fddc5bf2413e1061482f6d0093"
now = time.perf_counter


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def write(path, rows, keys=None):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inputs():
    model, ck, lock = locked_model(F42, "cpu")
    files = read(BASE / "manifest.json")
    old = read(BASE / "locked.json")
    cfg = read(BASE / "config.json")
    require(
        lock["checkpoint_sha256"] == HASH
        and digest(files) == ck["manifest"]
        and ck["meta"] == read(BASE / "labels.json"),
        "source mismatch",
    )
    require(
        len(files["train"]) == 2640
        and len(files["val"]) == 296
        and not files["extra_train"],
        "wrong splits",
    )
    train_hashes = {h for _, _, h in files["train"]}
    require(
        not train_hashes.intersection(
            h for s in ["val", "test"] for _, _, h in files[s]
        ),
        "split overlap",
    )
    require(
        sha(BASE / "val_logits.pt") == old["logits_sha256"]
        and digest(cfg) == old["config_sha256"]
        and old["calibration_split"] == "val",
        "stage1 mismatch",
    )
    base = load(BASE / "val_logits.pt")
    require(
        base["counts"].eq(1).all()
        and list(zip(base["y"].tolist(), base["z"].tolist()))
        == [tuple(r[:2]) for r in files["val"]],
        "validation order",
    )
    vkey = cache_key(model, cfg, files["val"])
    vdir = BASE.parent / "cache32" / vkey
    val_read_start = now()
    blocks = []
    for i in range(0, len(files["val"]), cfg["shard"]):
        p = vdir / f"{i}.pt"
        require(sha(p) == p.with_suffix(".sha").read_text(), "bad validation shard")
        blocks.append(load(p)[:, 0])
    val_load_s = now() - val_read_start
    val = model.embedding(torch.cat(blocks))
    torch.testing.assert_close(model.fine(val), base["f"], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(model.coarse(val), base["c"], atol=2e-5, rtol=1e-5)
    key = cache_key(model, ck["config"], files["train"])
    root = F42.parent / "feature_cache" / key
    print("Verified val cache. Loading 2640 training features", flush=True)
    t = now()
    train = torch.stack([load(root / f"{i}.pt") for i in range(len(files["train"]))])
    require(
        train.shape == (2640, 768)
        and torch.isfinite(train).all()
        and train.norm(dim=1).min() > 0,
        "training cache",
    )
    y = torch.tensor([r[0] for r in files["train"]])
    require(model.parents[y].tolist() == [r[1] for r in files["train"]], "parents")
    args = dict(
        x=model.embedding(train),
        y=y,
        parents=model.parents,
        paths=[f"train:{i}" for i in range(len(y))],
        hashes=[r[2] for r in files["train"]],
        splits=["train"] * len(y),
    )
    prov = dict(
        weight=HASH,
        manifest=ck["manifest"],
        val_cache=vkey,
        train_cache=key,
        val_load_s=val_load_s,
        train_load_s=now() - t,
        logits=old["logits_sha256"],
        training_rows=len(y),
        val_rows=len(val),
        backbone_calls=0,
    )
    return model, ck["meta"], base, val, args, old, cfg, prov


def outcome(v, par, r, cfg, y, z):
    s, i, j, p, q = decision(v, par, r["tf"], r["tc"], cfg)
    good = ((s == 2) & (i == y)) | ((s == 1) & (j == z))
    return s, good, torch.where(s == 2, p, q)


def quant(a):
    if not len(a):
        return {
            "n": 0,
            "mean": None,
            "p05": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p95": None,
        }
    return dict(
        n=len(a),
        mean=float(a.mean()),
        **{f"p{i:02}": float(a.quantile(i / 100)) for i in (5, 25, 50, 75, 95)},
    )


def count(x):
    return int(x.sum())


def acc(ok, mask):
    return float(ok[mask].float().mean()) if mask.any() else None


def utility_grid(root, table, cfg):
    grid = profiles(table, cfg)
    dump(root / "profiles.json", grid)
    write(
        root / "constraints.csv",
        [
            {
                **{
                    k: g[k]
                    for k in ("coverage", "fine", "coarse", "max_wrong", "feasible")
                },
                "n_pareto": len(g["pareto"]),
                "violations": json.dumps(g["failures"]),
            }
            for g in grid
        ],
    )
    for r in table:
        failed = constraints(r, cfg)
        r.update(feasible=not failed, failed=failed, utility=rank(r, cfg))
    ok = [r for r in table if r["feasible"]]
    dump(root / "utility_pareto.json", dict(all=pareto(table), feasible=pareto(ok)))
    return (
        max(
            ok,
            key=lambda r: (
                r["utility"],
                min(r["fine_ci95"][0], r["coarse_ci95"][0]),
                r["fine_n"],
            ),
        )
        if ok
        else None
    )


def variants():
    for name in [
        "KNN",
        "Proto",
        "MultiProto",
        "Gate",
        "Fusion",
        "OOD",
        "HierKNN",
        "HierFusion",
        "Utility2",
    ]:
        yield name, name, {}
    for k in [3, 10, 20]:
        for name in ["KNN", "HierKNN", "HierFusion"]:
            yield f"{name}-K{k}", name, dict(k=k)
    for a in [0.1, 0.3, 0.5]:
        yield f"HierFusion-A{int(a * 10)}", "HierFusion", dict(alpha=a)
    for top in [1, 3]:
        yield f"HierFusion-Top{top}", "HierFusion", dict(parent_top=top)


def curve(p, y):
    # Exact coverage at k/N; average errors within confidence ties.
    conf, pred = p.max(1)
    order = conf.argsort(descending=True, stable=True)
    _, idx, n = torch.unique_consecutive(
        conf[order], return_inverse=True, return_counts=True
    )
    errors = torch.bincount(idx, weights=(pred[order] != y[order]).double()) / n
    return (errors[idx].cumsum(0) / torch.arange(1, len(y) + 1)).tolist()


def plot(root, curves, policies):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for name, line in curves.items():
        if name.count("-") > 1:
            continue
        if name not in ("V32-Gate", "V32-OOD", "V32-Utility2"):
            axes[0].plot(
                [(i + 1) / len(line) for i in range(len(line))], line, label=name[4:]
            )
        points = policies[name]
        axes[1].scatter(list(points), list(points.values()), s=18, label=name[4:])
    for ax, title in zip(
        axes,
        [
            "Fine classification (tie averaged)",
            "Selective output (grid minima, unconstrained)",
        ],
    ):
        ax.set(title=title, xlabel="Coverage", ylabel="Conditional error")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(root / "risk_coverage.png", dpi=170)
    plt.close(fig)


@torch.no_grad()
def run(root):
    model, meta, base, val, args, old, bc, prov = inputs()
    par = model.parents
    y, z = base["y"], base["z"]
    n = len(y)
    ref = fuse(base, model, old["temperatures"])
    head = ref[0].argmax(1)
    truth = head == y
    ref_rule = old["validation_stats"]
    refstate, refgood, refconf = outcome(ref, par, ref_rule, bc, y, z)
    refbad = (refstate > 0) & ~refgood
    high = refbad & (refconf >= 0.9)
    require(
        count(truth) == 249 and count(refbad) == 15 and count(refgood) == 278,
        "Baseline differs",
    )
    grid = read(BASE / "threshold_search.json")
    require(all(row["n"] == n and "before_fold" not in row for row in grid), "old grid")
    root.mkdir(parents=True, exist_ok=False)
    dump(root / "source.json", prov)
    banks = {}
    summary = []
    curves = {}
    policies = {}
    changes = []
    distances = []
    ready = now()
    for tag, kind, extra in [("Base", "Base", {}), *variants()]:
        start = now()
        name = "V32-" + tag
        path = root / name
        path.mkdir()
        cfg = config(f"configs/V32-{kind}.json", **extra)
        require(
            all(
                cfg[k] == bc[k]
                for k in (
                    "arch",
                    "spec",
                    "pool",
                    "projection",
                    "bottleneck",
                    "normalize",
                    "mode",
                    "aspect",
                    "tta",
                    "cal_split",
                    "seed",
                    "cache",
                    "fine_head",
                    "coarse_head",
                    "unfreeze",
                    "rank",
                )
            ),
            "incompatible config",
        )
        require(
            cfg["cal_split"] == "val" and not cfg["singleton"], "invalid split or fold"
        )
        dump(path / "config.json", cfg)
        init = now()
        m = cfg["prototypes"]
        build = 0.0
        ev = {}
        if kind not in ("Utility2", "Base"):
            if m not in banks:
                banks[m] = Bank(**args, k=m)
                build = now() - init
            bank = banks[m]
            t = now()
            ev = bank.query(val, cfg["k"], cfg["vote"], cfg["knn_temp"])
            if kind in ("HierKNN", "HierFusion"):
                ev.update(
                    bank.conditional(
                        val,
                        cfg["k"],
                        cfg["vote"],
                        cfg["knn_temp"],
                        ref[1],
                        cfg["parent_top"],
                    )
                )
            query = now() - t
            if tag == "KNN":
                neighbors = ev["vote"].argmax(1)
                same = par[head] == z
                for group, mask in [
                    ("correct", truth),
                    ("error", ~truth),
                    ("sibling", ~truth & same),
                    ("cross", ~truth & ~same),
                ]:
                    for measure in ("nearest", "kth", "mean_distance", "prototype"):
                        distances.append(
                            dict(
                                group=group, metric=measure, **quant(ev[measure][mask])
                            )
                        )
                write(root / "distance_groups.csv", distances)
                write(
                    root / "evidence.csv",
                    [
                        dict(
                            index=i,
                            path=base["paths"][i],
                            true=int(y[i]),
                            head=int(head[i]),
                            knn=int(neighbors[i]),
                            nearest=float(ev["nearest"][i]),
                            prototype=float(ev["prototype"][i]),
                            neighbor_train_ids=ev["indices"][i].tolist(),
                            neighbor_labels=ev["neighbors"][i].tolist(),
                            neighbor_distances=ev["distances"][i].tolist(),
                        )
                        for i in range(n)
                    ],
                )
        else:
            query = 0.0
        out = dict(base, options=dict(cfg, parent_map=par.tolist()), evidence=ev)
        t = now()
        if kind in ("Base", "Utility2", "Gate", "OOD"):
            temps = old["temperatures"]
        else:
            temps = fit(out, model, cfg["calibration"])
        v = ref if kind in ("Base", "Utility2") else fuse(out, model, temps)
        cal = now() - t
        p, q = v[:2]
        require(torch.isfinite(p).all() and (p >= 0).all(), "nonfinite")
        torch.testing.assert_close(
            aggregate(p, par, model.nc), q, atol=1e-10, rtol=1e-10
        )
        torch.testing.assert_close(p.sum(1), torch.ones(n, dtype=p.dtype))
        t = now()
        if kind == "Base":
            table = grid
            r = ref_rule
            ok = True
        elif kind == "Utility2":
            table = [dict(row) for row in grid]
            r = utility_grid(path, table, cfg)
            ok = r is not None
            if not ok:
                r = selective(v, out, par, 2.0, 2.0, cfg)
        else:
            r, ok, table = search(v, out, par, cfg)
        search_s = now() - t
        st, good, conf = outcome(v, par, r, cfg, y, z)
        bad = (st > 0) & ~good
        require(
            count(bad) == round(n * r["wrong_rate"])
            and count(good) == round(n * r["correct_output_rate"]),
            "policy mismatch",
        )
        folded = selective(v, out, par, r["tf"], r["tc"], dict(cfg, singleton=True))
        results = report(out, v)
        for level in ("fine", "coarse"):
            names = meta[level + "_names"]
            with (path / (level + "_confusion.csv")).open(
                "x", encoding="utf-8-sig", newline=""
            ) as fh:
                w = csv.writer(fh)
                w.writerow(["actual/predicted", *names])
                w.writerows(
                    [[a, *b] for a, b in zip(names, results[level]["confusion"])]
                )
        pred = p.argmax(1)
        hit = pred == y
        rescued = hit & ~truth
        lost = ~hit & truth
        accepted = st > 0
        mask = q.argmax(1) == z
        multi = torch.bincount(par)[z] > 1
        fixed, fg, _ = outcome(v, par, ref_rule, cfg, y, z)
        detail = []
        for i in range(n):
            item = dict(
                experiment=name,
                index=i,
                path=base["paths"][i],
                truth=meta["fine_names"][y[i]],
                head=meta["fine_names"][head[i]],
                prediction=meta["fine_names"][pred[i]],
                confidence=float(p[i].max()),
                parent=meta["coarse_names"][q[i].argmax()],
                base_state=int(refstate[i]),
                state=int(st[i]),
                fine_change=int(hit[i]) - int(truth[i]),
                output_correct_change=int(good[i]) - int(refgood[i]),
                new_output_error=bool(bad[i] and not refbad[i]),
                prevented_output_error=bool(refbad[i] and not bad[i]),
                high_error_rejected=bool(high[i] and st[i] == 0),
                correct_rejected=bool(refgood[i] and st[i] == 0),
            )
            detail.append(item)
            if any(
                item[k]
                for k in (
                    "fine_change",
                    "output_correct_change",
                    "new_output_error",
                    "prevented_output_error",
                )
            ):
                changes.append(item)
        write(path / "samples.csv", detail)
        curves[name] = curve(p, y)
        require(
            abs(curves[name][-1] - (1 - results["fine"]["accuracy"])) < 1e-10,
            "curve endpoint",
        )
        minima = {}
        for row in table:
            a = n - row["reject_n"]
            if a:
                minima[a] = min(minima.get(a, 1.0), row["selective_error"])
        policies[name] = {a / n: v0 for a, v0 in minima.items()}
        agreement = float((head == ev["vote"].argmax(1)).float().mean()) if ev else None
        row = dict(
            experiment=name,
            n=n,
            k=cfg["k"],
            alpha=cfg["alpha"],
            parent_top=cfg["parent_top"],
            feasible=ok,
            feasible_pairs=sum(row["feasible"] for row in table),
            fine_temperature=temps[0],
            coarse_temperature=temps[1],
            fine_threshold=r["tf"],
            coarse_threshold=r["tc"],
            fine_acc=results["fine"]["accuracy"],
            fine_f1=results["fine"]["f1_macro_present"],
            coarse_acc=results["coarse"]["accuracy"],
            coarse_f1=results["coarse"]["f1_macro_present"],
            multi_acc=results["multi_accuracy"],
            singleton_acc=results["singleton_accuracy"],
            parent_correct_acc=acc(hit, mask),
            multi_parent_correct_acc=acc(hit, multi & mask),
            same_parent_errors=results["sibling_errors"],
            cross_parent_errors=results["cross_parent_errors"],
            fine_corrected=count(rescued),
            fine_lost=count(lost),
            net=count(hit) - count(truth),
            head_knn_agreement=agreement,
            fine_selective=r["fine_acc"],
            coarse_selective=r["coarse_acc"],
            fine_n=r["fine_n"],
            coarse_n=r["coarse_n"],
            rejected=r["reject_n"],
            fcc=r["fine_correct_coverage"],
            semantic_fcc=folded["fine_correct_coverage"],
            semantic_output=folded["fine_output_coverage"],
            coverage=r["coverage"],
            wrong_rate=r["wrong_rate"],
            risk=r["selective_error"],
            correct_rate=r["correct_output_rate"],
            correct=count(good),
            wrong=count(bad),
            new_output_error=count(bad & ~refbad),
            new_output_correct=count(good & ~refgood),
            high_base_errors=count(high),
            high_intercept=count(high & ~bad) if ok else None,
            high_rejected=count(high & ~accepted) if ok else None,
            correct_rejected=count(refgood & ~accepted) if ok else None,
            fixed_high_rejected=count(high & (fixed == 0)),
            fixed_correct_rejected=count(refgood & (fixed == 0)),
            fixed_error_rejected=count(refbad & (fixed == 0)),
            risk_at_base_count=minima.get(n - ref_rule["reject_n"]),
            fine_risk_at_base_count=curves[name][n - ref_rule["reject_n"] - 1],
            bank_s=build,
            query_s=query,
            calibration_s=cal,
            threshold_s=search_s,
        )
        for level in ("fine", "coarse"):
            for metric in ("ece_10", "nll", "brier"):
                row[level + "_" + metric] = results[level + "_calibration"][metric]
        dump(
            path / "metrics.json",
            dict(
                classification=results,
                selective=r,
                semantic=folded,
                feasible=ok,
                unknown_auroc=None,
                unknown_fpr95=None,
            ),
        )
        dump(path / "grid.json", table)
        dump(path / "pareto.json", frontier(table))
        torch.save(
            dict(
                fine=p,
                coarse=q,
                state=st,
                targets=y,
                indices=ev.get("indices"),
                effective_k=ev.get("effective_k"),
            ),
            path / "predictions.pt",
        )
        row["total_s"] = now() - start
        summary.append(row)
        print(
            name,
            ok,
            "fine",
            count(hit),
            "correct",
            count(good),
            "wrong",
            count(bad),
            "rejected",
            r["reject_n"],
            flush=True,
        )
    write(root / "changes.csv", changes)
    write(root / "summary.csv", summary)
    dump(root / "summary.json", summary)
    write(
        root / "matched_risk.csv",
        [
            dict(accepted=i, coverage=i / n, **{k: v[i - 1] for k, v in curves.items()})
            for i in range(1, n + 1)
        ],
    )
    write(
        root / "policy_risk.csv",
        [
            dict(
                accepted=i,
                coverage=i / n,
                **{k: v.get(i / n) for k, v in policies.items()},
            )
            for i in range(1, n + 1)
        ],
    )
    plot(root, curves, policies)
    prov.update(setup_s=ready - START, total_s=now() - START)
    dump(root / "timing.json", prov)
    print(root, prov["total_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    require(not a.out.exists(), "output exists")
    torch.set_num_threads(4)
    with threadpool_limits(1, user_api="blas"), threadpool_limits(4, user_api="openmp"):
        run(a.out)

