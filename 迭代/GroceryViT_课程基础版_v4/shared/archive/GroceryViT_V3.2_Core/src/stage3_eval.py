"""Paired dev reports and locked external evaluation. No fitting on external labels."""

import csv
import math
from time import perf_counter

import torch

from .data import dump
from .features import save_pt
from .model import aggregate, joint_log
from .policy import decision, report, search, selective
from .risk import combined, rank, temperatures
from .utility2 import constraints


def csvrows(path, rows, fields=None):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def paired(ref, pred, y):
    d = (pred == y).int() - (ref == y).int()
    plus = int((d > 0).sum())
    minus = int((d < 0).sum())
    n = plus + minus
    p = min(
        1.0, (2 * sum(math.comb(n, i) for i in range(min(plus, minus) + 1))) / (2**n)
    )
    rng = torch.Generator().manual_seed(2026)
    samples = d[torch.randint(len(y), (2000, len(y)), generator=rng)].float().mean(1)
    lo, hi = samples.quantile(torch.tensor([0.025, 0.975])).tolist()
    return dict(
        corrected=plus,
        introduced=minus,
        net=plus - minus,
        delta=(plus - minus) / len(y),
        mcnemar_p=p,
        ci_low=lo,
        ci_high=hi,
    )


def rule(r, ok):
    return dict(tf=r["tf"], tc=r["tc"], feasible=ok)


def fit_rules(v, out, par, cfg, utility):
    r, ok, table = search(v, out, par, cfg)
    valid = [a for a in table if not constraints(a, utility)]
    u = (
        max(
            valid,
            key=lambda a: (
                rank(a, utility),
                min(a["fine_ci95"][0], a["coarse_ci95"][0]),
                a["fine_n"],
            ),
        )
        if valid
        else {"tf": 2.0, "tc": 2.0}
    )
    return dict(base=rule(r, ok), utility2=rule(u, bool(valid))), table


def policy_values(v, out, par, cfg, rules):
    def evaluate(k, fold=False):
        r = rules[k]
        return dict(
            selective(v, out, par, r["tf"], r["tc"], dict(cfg, singleton=fold)),
            dev_feasible=r["feasible"],
        )

    return dict(
        base=evaluate("base"),
        utility2=evaluate("utility2"),
        singleton=evaluate("base", True),
    )


def conditional_acc(hit, mask):
    return float(hit[mask].double().mean()) if mask.any() else None


def render_training(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, key, title in zip(
        axes, ["acc", "loss"], ["Raw fine accuracy", "Hierarchical + auxiliary loss"]
    ):
        for split in ["train", "val"]:
            ax.plot(
                [r["epoch"] for r in rows],
                [r[split + "_" + key] for r in rows],
                label=split,
            )
        ax.set(xlabel="Epoch", title=title)
        ax.legend()
    fig.savefig(path / "training.png", dpi=150)
    plt.close(fig)


def detailed(path, out, meta, v, refs, policies):
    p, q = v[:2]
    y, z = out["y"], out["z"]
    par = torch.tensor(meta["parents"])
    pred = p.argmax(1)
    hit = pred == y
    pc = q.argmax(1) == z
    metrics = report(out, v)
    metrics["parent_correct_acc"] = conditional_acc(hit, pc)
    metrics["parent_correct_n"] = int(pc.sum())
    metrics["multi_parent_top1_correct_acc"] = conditional_acc(
        hit, pc & (torch.bincount(par)[z] > 1)
    )
    metrics["paired"] = {k: paired(ref, pred, y) for k, ref in refs.items()}
    metrics["policies"] = policies
    for level in ["fine", "coarse"]:
        names = meta[level + "_names"]
        with (path / (level + "_confusion.csv")).open(
            "x", encoding="utf-8-sig", newline=""
        ) as f:
            w = csv.writer(f)
            w.writerow(["actual/predicted", *names])
            w.writerows(
                [[name, *row] for name, row in zip(names, metrics[level]["confusion"])]
            )
    groups = []
    for j, children in enumerate(torch.bincount(par).tolist()):
        if children < 2:
            continue
        mask = z == j
        groups.append(
            dict(
                parent=meta["coarse_names"][j],
                children=children,
                n=int(mask.sum()),
                correct=int((hit & mask).sum()),
                fine_acc=conditional_acc(hit, mask),
                parent_acc=conditional_acc(pc, mask),
                fine_given_parent=conditional_acc(hit, mask & pc),
                sibling_errors=int((mask & ~hit & (par[pred] == j)).sum()),
                cross_errors=int((mask & (par[pred] != j)).sum()),
            )
        )
    csvrows(path / "parents.csv", groups)
    r = policies["base"]
    st = decision(v, par, r["tf"], r["tc"], out["options"])[0]
    names = meta["fine_names"]
    rows = []
    changed = []
    for i, item in enumerate(out["paths"]):
        row = dict(
            index=i,
            path=item,
            truth=names[y[i]],
            fine=names[pred[i]],
            coarse=meta["coarse_names"][q[i].argmax()],
            fine_prob=float(p[i].max()),
            coarse_prob=float(q[i].max()),
            state=int(st[i]),
        )
        for key, ref in refs.items():
            row[key] = names[ref[i]]
            row[key + "_delta"] = int(hit[i]) - int(ref[i] == y[i])
        rows.append(row)
        if any(row[k + "_delta"] for k in refs):
            changed.append(row)
    csvrows(path / "samples.csv", rows)
    csvrows(path / "changes.csv", changed, list(rows[0]))
    save_pt(dict(p=p, q=q, y=y, z=z, state=st), path / "predictions.pt")
    dump(path / "metrics.json", metrics)
    return metrics


@torch.no_grad()
def evaluate(
    path,
    meta,
    out,
    fixed,
    base_thresholds,
    utility,
    train_logits=None,
    comparators=None,
    locks=None,
):
    from stage2 import curve

    par = torch.tensor(meta["parents"])
    y = out["y"]
    cfg = out["options"]
    summary = []
    fitted = {}
    for mode in ("raw", "fixed", "grid"):
        start = perf_counter()
        if locks is None:
            temp = {"raw": [1.0, 1.0], "fixed": fixed}.get(mode)
            if temp is None:
                temp = temperatures(out, par, "grid")
                if temp[1] != fixed[1]:
                    raise ValueError("coarse grid optimum changed")
        else:
            temp = locks[mode]["temperature"]
        v = combined(out, par, temp)
        p, q = v[:2]
        expected = (out["c"].double() / temp[1]).softmax(1)
        torch.testing.assert_close(q, expected, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(
            aggregate(p, par, q.size(1)), expected, atol=1e-10, rtol=1e-10
        )
        dest = path / mode
        dest.mkdir()
        table = None
        if locks is None:
            rules, table = fit_rules(v, out, par, cfg, utility)
            dump(dest / "thresholds.json", table)
        else:
            rules = locks[mode]["rules"]
        fitted[mode] = dict(temperature=temp, rules=rules)
        policies = policy_values(v, out, par, cfg, rules)
        policies["f42_thresholds"] = selective(v, out, par, *base_thresholds, cfg)
        elapsed = perf_counter() - start
        refs = {
            "F42": joint_log(
                out["ref_f"].double(),
                out["c"].double(),
                par,
                *([1.0, 1.0] if mode == "raw" else fixed),
            ).argmax(1)
        }
        for key, folder in (comparators or {}).items():
            a = torch.load(
                folder / mode / "predictions.pt", weights_only=True, map_location="cpu"
            )
            if not torch.equal(a["y"], y) or not torch.equal(a["z"], out["z"]):
                raise ValueError("paired order")
            refs[key] = a["p"].argmax(1)
        m = detailed(dest, out, meta, v, refs, policies)
        risks = curve(p, y)
        if abs(risks[-1] + m["fine"]["accuracy"] - 1) > 1e-9:
            raise ValueError("risk alignment")
        csvrows(
            dest / "risk.csv",
            [
                dict(accepted=i + 1, coverage=(i + 1) / len(y), fine_risk=r)
                for i, r in enumerate(risks)
            ],
        )
        train_acc = None
        if train_logits is not None:
            f, c, ty = train_logits
            train_acc = float(
                (joint_log(f.double(), c.double(), par, *temp).argmax(1) == ty)
                .double()
                .mean()
            )
        row = dict(
            mode=mode,
            n=len(y),
            fine_temperature=temp[0],
            coarse_temperature=temp[1],
            train_acc=train_acc,
            gap=train_acc - m["fine"]["accuracy"] if train_acc is not None else None,
            policy_s=elapsed,
        )
        for level in ["fine", "coarse"]:
            for k in ("accuracy", "top3", "f1_macro_present", "f1_macro_all"):
                row[level + "_" + k] = m[level][k]
            for k in ("ece_10", "nll", "brier"):
                row[level + "_" + k] = m[level + "_calibration"][k]
        for k in (
            "sibling_errors",
            "cross_parent_errors",
            "multi_accuracy",
            "singleton_accuracy",
            "parent_correct_acc",
            "multi_parent_top1_correct_acc",
        ):
            row[k] = m[k]
        for key, val in m["paired"].items():
            row.update({key + "_" + k: v for k, v in val.items()})
        for name, pol in policies.items():
            for k in (
                "tf",
                "tc",
                "dev_feasible",
                "fine_correct_coverage",
                "coverage",
                "wrong_rate",
                "correct_output_rate",
                "selective_error",
                "fine_n",
                "coarse_n",
                "reject_n",
            ):
                row[name + "_" + k] = pol.get(k)
        for pct in (95, 97, 98, 99):
            row[f"fine_risk_{pct}"] = risks[round(len(y) * pct / 100) - 1]
        row["fine_risk_293"] = risks[292] if len(y) == 296 else None
        if table is not None:
            row["policy_risk_at_293"] = min(
                (
                    r["selective_error"]
                    for r in table
                    if r["feasible"] and r["n"] - r["reject_n"] == 293
                ),
                default=None,
            )
        summary.append(row)
    return summary, fitted
