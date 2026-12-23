"""Hierarchical calibration and development-set diagnostics."""

import math

import torch
from torch.nn import functional as F

from .model import aggregate, joint_log


def gap_entropy(p):
    a = p.topk(min(2, p.size(1)), 1).values
    return a[:, 0] - (a[:, 1] if p.size(1) > 1 else 0), -(
        p * p.clamp_min(1e-30).log()
    ).sum(1) / math.log(max(2, p.size(1)))


def distribution(out, par, t):
    # Work in log space, including ragged views and arithmetic mixtures.
    cfg = out["options"]
    lp = joint_log(out["f"].double(), out["c"].double(), par, *t)
    if "local_experts" in out:
        from .local_pool import fuse_experts
        lp = fuse_experts(lp, out["c"].double(), par, t, **out["local_experts"])
    counts = out["counts"]
    if len(lp) != len(counts):
        ids = torch.arange(len(counts)).repeat_interleave(counts)
        idx = ids[:, None].expand_as(lp)
        zeros = lp.new_zeros(len(counts), lp.size(1))
        if cfg["geometric"]:
            avg = F.log_softmax(zeros.index_add(0, ids, lp) / counts[:, None], 1)
        else:
            peak = (
                torch.full_like(zeros, -torch.inf)
                .scatter_reduce(0, idx, lp, "amax")
                .detach()
            )
            avg = (
                peak
                + (
                    zeros.index_add(0, ids, (lp - peak[ids]).exp()) / counts[:, None]
                ).log()
            )
    else:
        avg = lp
    ev = out.get("evidence")
    mode = cfg["branch"]
    if mode in ("knn_only", "prototype_only", "probability_fusion"):
        r = (
            ev["proto" if mode == "prototype_only" else "vote"]
            .double()
            .clamp_min(1e-30)
        )
        r = r / r.sum(1, keepdim=True)
        if mode == "probability_fusion":
            a = cfg["alpha"]
            avg = torch.logaddexp(avg + math.log1p(-a), r.log() + math.log(a))
        else:
            avg = r.log()
    nc = out["c"].size(1)
    idx = par.expand_as(avg)
    peak = (
        avg.new_full((len(avg), nc), -torch.inf)
        .scatter_reduce(1, idx, avg, "amax")
        .detach()
    )
    cq = peak + aggregate((avg - peak.gather(1, idx)).exp(), par, nc).log()
    if mode in ("hier_knn", "hier_fusion"):
        avg = hierarchical_log(
            avg, cq, par, ev["conditional"], 1.0 if mode == "hier_knn" else cfg["alpha"]
        )
    return avg, cq, lp


def hierarchical_log(head, coarse, par, votes, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha")
    v = votes.to(head)
    v = torch.where(v.isfinite() & (v > 0), v, 0.0)
    mass = aggregate(v, par, coarse.size(1))[:, par]
    cond = v / mass.clamp_min(1e-30)
    knn = coarse[:, par] + cond.clamp_min(1e-30).log()
    mix = (
        knn
        if alpha == 1
        else head
        if alpha == 0
        else torch.logaddexp(head + math.log1p(-alpha), knn + math.log(alpha))
    )
    return torch.where(mass > 0, mix, head)


def temperatures(out, par, method):
    if method == "raw" or out["options"]["branch"] in ("knn_only", "prototype_only"):
        return [1.0, 1.0]

    def objective(t, part=None):
        p, q, _ = distribution(out, par, t)
        coarse = F.nll_loss(q, out["z"])
        cond = F.nll_loss(p, out["y"]) - coarse
        if part is not None:
            return [cond, coarse][part]
        return cond + (out["options"]["beta"] if method == "weighted" else 1.0) * coarse

    grid = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0]
    if method == "grid":
        return min(([a, b] for a in grid for b in grid), key=objective)
    result = torch.zeros(2, dtype=torch.double)
    for part in [1, 0] if method == "separate" else [None]:
        mask = torch.ones(2) if part is None else torch.eye(2)[part]
        d = torch.zeros_like(result, requires_grad=True)
        opt = torch.optim.LBFGS([d], max_iter=40, line_search_fn="strong_wolfe")

        def closure(opt=opt, result=result, mask=mask, d=d, part=part):
            opt.zero_grad()
            loss = objective((result + mask * d).clamp(-3, 3).exp(), part)
            loss.backward()
            return loss

        opt.step(closure)
        trial = (result + mask * d.detach()).clamp(-3, 3)
        if torch.isfinite(trial).all() and objective(trial.exp(), part) <= objective(
            result.exp(), part
        ):
            result = trial
    return result.exp().tolist()


def combined(out, par, t):
    lp, lq, v = distribution(out, par, t)
    p, q = lp.exp(), lq.exp()
    counts = out["counts"]
    ids = torch.arange(len(counts)).repeat_interleave(counts)

    def agree(x, y):
        matches = (x.argmax(1) == y.argmax(1)[ids]).float()
        return torch.zeros(len(y)).index_add(0, ids, matches) / counts

    ev = out.get("evidence", {})
    if ev:
        ev = dict(
            ev,
            classifier=distribution(
                dict(out, options=dict(out["options"], branch="classifier_only")),
                par,
                t,
            )[0].argmax(1)
            if out["options"]["conflict"] != "ignore"
            else p.argmax(1),
            predicted=ev["fine_dist"].gather(1, p.argmax(1, keepdim=True)).flatten(),
        )
    return p, q, agree(v, p), agree(aggregate(v.exp(), par, q.size(1)), q), ev


def gate(state, fi, ci, values, par, cfg):
    ev = values[4]
    if ev:
        if cfg["branch"] == "evidence_gate" or cfg["conflict"] != "ignore":
            bad = ev["vote"].argmax(1) != ev.get("classifier", fi)
            state[bad & (state == 2)] = 1
            state[ev["coarse_vote"].argmax(1) != ci] = 0
            if cfg["conflict"] == "reject":
                state[bad] = 0
        for key, limit in cfg["ood"].items():
            state[ev[key] < limit if key == "proto_margin" else ev[key] > limit] = 0
    if cfg["singleton"]:
        only = torch.bincount(par)[ci] == 1
        fold = (state == 1) & only
        fi[fold] = (par[None, :] == ci[fold, None]).long().argmax(1)
        state[fold] = 2
    return state, fi


def rank(r, cfg):
    return (
        cfg["wf"] * r["fine_correct_coverage"]
        + cfg["wc"] * r["coarse_correct_coverage"]
        - cfg["error_cost"] * r["wrong_rate"]
    )


def frontier(table):
    valid = [r for r in table if r["coverage"] > 0]
    best = math.inf
    curve = []
    for r in sorted(
        valid,
        key=lambda x: (
            -x["coverage"],
            x["selective_error"],
            -x["fine_correct_coverage"],
        ),
    ):
        if r["selective_error"] < best:
            best = r["selective_error"]
            curve.append(
                {
                    k: r[k]
                    for k in (
                        "tf",
                        "tc",
                        "coverage",
                        "selective_error",
                        "fine_correct_coverage",
                        "feasible",
                    )
                }
            )
    return curve


def bootstrap(values, out, par, cfg):
    from .policy import search

    gen = torch.Generator().manual_seed(cfg["seed"])
    rows = []
    for _ in range(cfg["bootstrap"]):
        i = torch.randint(len(out["y"]), (len(out["y"]),), generator=gen)
        v = tuple(x[i] for x in values[:4]) + ({k: x[i] for k, x in values[4].items()},)
        r, ok, _ = search(v, {k: out[k][i] for k in ("y", "z")}, par, cfg)
        rows.append(
            dict(
                tf=r["tf"],
                tc=r["tc"],
                met=ok,
                coverage=r["coverage"],
                wrong=r["wrong_rate"],
            )
        )
    return rows
