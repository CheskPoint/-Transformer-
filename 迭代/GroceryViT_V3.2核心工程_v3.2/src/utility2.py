"""Filter a cached, unfolded grid. No fitting or threshold relaxation."""

from itertools import product


def constraints(row, cfg):
    if "before_fold" in row:
        raise ValueError("unfolded rows required")
    failed = []
    for level in ("fine", "coarse"):
        if row[level + "_n"] < cfg["min_support"]:
            failed.append(level + "_support")
        if row[level + "_acc"] is None or row[level + "_acc"] < cfg[level + "_target"]:
            failed.append(level + "_accuracy")
        if row[level + "_ci95"][0] < cfg["wilson_floor"]:
            failed.append(level + "_wilson")
    if row["coverage"] < cfg["min_coverage"]:
        failed.append("coverage")
    if row["wrong_rate"] > cfg["max_wrong"]:
        failed.append("wrong_rate")
    if row["fine_correct_coverage"] < cfg["min_fine"]:
        failed.append("fine_coverage")
    return failed


def pareto(rows):
    def vec(r):
        return (
            r["fine_correct_coverage"],
            r["coarse_correct_coverage"],
            -r["wrong_rate"],
        )

    points = {vec(r) for r in rows}
    front = {
        x
        for x in points
        if not any(x != y and all(a >= b for a, b in zip(y, x)) for y in points)
    }
    return [r for r in rows if vec(r) in front]


def profiles(table, cfg):
    from .risk import rank
    from collections import Counter

    output = []
    for coverage, fine, coarse, wrong in product(
        [0.95, 0.97, 0.98], [0.95, 0.97], [0.93, 0.95], [0.04, 0.05]
    ):
        c = dict(
            cfg,
            min_coverage=coverage,
            fine_target=fine,
            coarse_target=coarse,
            max_wrong=wrong,
        )
        reasons = [constraints(r, c) for r in table]
        ok = [r for r, f in zip(table, reasons) if not f]
        front = pareto(ok)
        winners = []
        if front:
            for wc, cost in product([0.4, 0.6, 0.8], [2, 3, 5]):

                def score(r, w=wc, l=cost):
                    return rank(r, dict(cfg, wc=w, error_cost=l))

                best = max(
                    front,
                    key=lambda r: (
                        score(r),
                        min(r["fine_ci95"][0], r["coarse_ci95"][0]),
                        r["fine_n"],
                    ),
                )
                winners.append(
                    dict(
                        wc=wc,
                        cost=cost,
                        tf=best["tf"],
                        tc=best["tc"],
                        utility=score(best),
                    )
                )
        output.append(
            dict(
                coverage=coverage,
                fine=fine,
                coarse=coarse,
                max_wrong=wrong,
                feasible=len(ok),
                failures=dict(Counter(a for f in reasons for a in f)),
                threshold_ids=[i for i, v in enumerate(reasons) if not v],
                pareto=front,
                winners=winners,
            )
        )
    return output
