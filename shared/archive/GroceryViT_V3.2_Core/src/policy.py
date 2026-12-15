"""All policies operate on the same per-view logits, including during calibration."""

import math
import time

import torch
from torch.nn import functional as F

from . import risk
from .eval import calibration_metrics, metrics, stats
from .model import decide, probabilities


@torch.no_grad()
def infer(model, loader, device, cfg):
    if cfg.get("v32"):
        from .inference import infer32

        return infer32(model, loader, device, cfg)
    model.eval()
    fs = []
    cs = []
    labels = []
    groups = []
    paths = []
    counts = []
    times = []
    for batch, y, z, names in loader:
        labels.append(y)
        groups.append(z)
        paths.extend(names)
        for image in batch:
            start = time.perf_counter()
            x = image[None].to(device)
            f, c = model(x)
            extra = cfg["tta"] == "fixed_tta"
            if cfg["tta"] == "adaptive_tta":
                # Fixed raw gate keeps view selection independent of fitted temperatures.
                p, q = model.probs(f, c)
                extra = bool(
                    (p.max() < cfg["trigger"])
                    | (q.max() < cfg["trigger"])
                    | (model.parents[p.argmax()] != q.argmax())
                )
            fv = [f]
            cv = [c]
            if extra:
                h, w = x.shape[-2:]
                for scale in (1.04, 1.09):
                    v = F.interpolate(
                        x,
                        scale_factor=scale,
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    )
                    i, j = (v.size(2) - h) // 2, (v.size(3) - w) // 2
                    a, b = model(v[:, :, i : i + h, j : j + w])
                    fv.append(a)
                    cv.append(b)
                if cfg["tta_flip"]:
                    a, b = model(x.flip(-1))
                    fv.append(a)
                    cv.append(b)
            fs.append(torch.cat(fv).cpu())
            if c is not None:
                cs.append(torch.cat(cv).cpu())
            counts.append(len(fv))
            times.append(1000 * (time.perf_counter() - start))
    n = len(times)
    report = {
        "trigger_rate": sum(i > 1 for i in counts) / n,
        "forwards": sum(counts),
        "ms_median": float(torch.tensor(times).quantile(0.5)),
        "ms_p95": float(torch.tensor(times).quantile(0.95)),
        "total_ms": sum(times),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    return {
        "f": torch.cat(fs),
        "c": torch.cat(cs) if cs else None,
        "y": torch.cat(labels),
        "z": torch.cat(groups),
        "counts": torch.tensor(counts),
        "paths": paths,
        "performance": report,
    }


def fuse(out, model, temps):
    par = model.parents.cpu()
    if "options" in out:
        return risk.combined(out, par, temps)
    p, q = probabilities(out["f"], out["c"], par, model.nc, model.mode, *temps)
    counts = out["counts"]
    ids = torch.arange(len(counts)).repeat_interleave(counts)

    def combine(v):
        avg = v.new_zeros(len(counts), v.size(1)).index_add(0, ids, v) / counts[:, None]
        matches = (v.argmax(1) == avg.argmax(1)[ids]).float()
        agreement = matches.new_zeros(len(counts)).index_add(0, ids, matches) / counts
        return avg, agreement

    p, af = combine(p)
    q, ac = combine(q)
    return p, q, af, ac


def fit(out, model, method):
    if "options" in out:
        return risk.temperatures(out, model.parents.cpu(), method)
    if method == "raw":
        return [1.0, 1.0]

    def objective(t):
        p, q, *_ = fuse(out, model, t)
        loss = F.nll_loss(p.clamp_min(1e-30).log(), out["y"])
        if model.mode == "dual":
            loss = loss + F.nll_loss(q.clamp_min(1e-30).log(), out["z"])
        return loss

    if method == "grid":
        grid = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0]
        return min(
            ([i, j] for i in grid for j in (grid if out["c"] is not None else [1.0])),
            key=lambda t: float(objective(t)),
        )
    log_t = torch.zeros(2, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], max_iter=40, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        v = objective(log_t.clamp(-3, 3).exp())
        v.backward()
        return v

    opt.step(closure)
    result = log_t.detach().clamp(-3, 3).exp()
    if not torch.isfinite(result).all() or objective(result) > objective([1.0, 1.0]):
        return [1.0, 1.0]
    return result.tolist()


def decision(values, par, tf, tc, cfg):
    p, q, af, ac = values[:4]
    state, fi, ci, pf, pc = decide(p, q, par, tf, tc)

    def eligible(v, agree):
        top = v.topk(min(2, v.size(1)), 1).values
        gap = top[:, 0] - top[:, 1] if v.size(1) > 1 else top[:, 0]
        entropy = -(v * v.clamp_min(1e-30).log()).sum(1)
        if cfg.get("v32"):
            gap, entropy = risk.gap_entropy(v)
        return (
            (gap >= cfg["margin"])
            & (entropy <= cfg["entropy"])
            & (agree >= cfg["agreement"])
        )

    state[(state == 2) & ~eligible(p, af)] = 1
    state[~eligible(q, ac)] = 0
    if cfg.get("v32"):
        state, fi = risk.gate(state, fi, ci, values, par, cfg)
        pf = p.gather(1, fi[:, None]).flatten()
    return state, fi, ci, pf, pc


def wilson(rate, n):
    if not n:
        return [0.0, 1.0]
    a = 1.96**2
    mid = rate + a / (2 * n)
    radius = 1.96 * math.sqrt((rate * (1 - rate) + a / (4 * n)) / n)
    return [
        max(0.0, (mid - radius) / (1 + a / n)),
        min(1.0, (mid + radius) / (1 + a / n)),
    ]


def selective(values, out, par, tf, tc, cfg):
    state, fi, *_ = decision(values, par, tf, tc, cfg)
    s = stats(*values[:2], out["y"], out["z"], par, tf, tc, state, fi)
    if cfg.get("singleton"):
        raw = selective(values, out, par, tf, tc, dict(cfg, singleton=False))
        s["before_fold"] = {
            k: raw[k]
            for k in (
                "fine_correct_coverage",
                "fine_output_coverage",
                "coverage",
                "wrong_rate",
            )
        }
    for key in ("fine", "coarse"):
        s[key + "_ci95"] = wilson(s[key + "_acc"], s[key + "_n"])
    return dict(tf=tf, tc=tc, **s)


def search(values, out, par, cfg):
    grid = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]
    table = [selective(values, out, par, i, j, cfg) for i in grid for j in grid]
    feasible = [
        r
        for r in table
        if all(
            r[k + "_n"] >= cfg["min_support"]
            and r[k + "_acc"] >= cfg.get(k + "_target", cfg["target"])
            and r[k + "_ci95"][0] >= cfg["wilson_floor"]
            for k in ("fine", "coarse")
        )
    ]

    if cfg.get("v32"):
        for r in table:
            r["utility"] = risk.rank(r, cfg)
            r["feasible"] = (
                r in feasible
                and r["coverage"] >= cfg["min_coverage"]
                and r["wrong_rate"] <= cfg["max_wrong"]
                and r["fine_correct_coverage"] >= cfg["min_fine"]
            )
        feasible = [r for r in table if r["feasible"]]

    def rank(r):
        return (
            r["utility"]
            if cfg.get("utility")
            else r["coverage"] - cfg["error_cost"] * r["wrong_rate"],
            min(r["fine_ci95"][0], r["coarse_ci95"][0]),
            r["fine_n"],
        )

    # Explicitly abstain when no setting satisfies both support and accuracy.
    return (
        (
            max(feasible, key=rank)
            if feasible
            else selective(values, out, par, 2.0, 2.0, cfg)
        ),
        bool(feasible),
        table,
    )


def report(out, values):
    result = {}
    for level, v, y in zip(("fine", "coarse"), values, out_labels(out)):
        result[level] = metrics(y, v, v.shape[1])
        result[level + "_calibration"] = calibration_metrics(v, y)
    if "options" in out:
        p, q = values[:2]
        y, z = out_labels(out)
        result["coarse_high_confidence_errors"] = int(
            ((q.argmax(1) != z) & (q.max(1).values >= 0.9)).sum()
        )
        par = torch.tensor(out["options"]["parent_map"])
        pred = p.argmax(1)
        wrong = pred != y
        same = par[pred] == z
        multi = torch.bincount(par)[z] > 1

        def accuracy(mask):
            return float((~wrong[mask]).float().mean()) if mask.any() else None

        result.update(
            singleton_accuracy=accuracy(~multi),
            multi_accuracy=accuracy(multi),
            multi_parent_correct_accuracy=accuracy(multi & same),
            multi_support=int(multi.sum()),
            singleton_support=int((~multi).sum()),
            sibling_errors=int((wrong & same).sum()),
            cross_parent_errors=int((wrong & ~same).sum()),
            sibling_fraction=float(same[wrong].float().mean()) if wrong.any() else None,
            high_confidence_errors=int((wrong & (p.max(1).values >= 0.9)).sum()),
            fine_errors=torch.bincount(y[wrong], minlength=len(par)).tolist(),
        )
    return result


def out_labels(out):
    return out["y"], out["z"]
