from .inference import first_view
from .policy import decision
from .risk import combined


def tta_delta(out, values, temps, par, tf, tc, cfg):
    """Counterfactual at the same temperatures and thresholds, no extra forward."""
    if cfg["tta"] == "single_view":
        return None
    first = combined(first_view(out), par, temps)
    y, z = out["y"], out["z"]

    def outcomes(v):
        s, i, j, *_ = decision(v, par, tf, tc, cfg)
        return (
            v[0].argmax(1) == y,
            ((s == 2) & (i != y)) | ((s == 1) & (j != z)),
            s == 0,
        )

    a, b, r = outcomes(first)
    c, d, t = outcomes(values)
    return dict(
        fine_rescued=int((c & ~a).sum()),
        fine_lost=int((a & ~c).sum()),
        new_wrong_outputs=int((d & ~b).sum()),
        removed_wrong_outputs=int((b & ~d).sum()),
        reject_delta=int(t.sum() - r.sum()),
        extra_forwards=int((out["counts"] - 1).sum()),
        mean_fine_agreement=float(values[2].mean()),
        mean_coarse_agreement=float(values[3].mean()),
    )


def matched(
    table, coverages=(0.5, 0.75, 0.9, 0.95, 0.99), risks=(0.01, 0.03, 0.05, 0.1)
):
    """Best achievable risk at or above coverage and vice versa, without interpolation."""
    points = [r for r in table if r["coverage"] > 0]
    return dict(
        min_risk_at_coverage={
            v: min(
                (r["selective_error"] for r in points if r["coverage"] >= v),
                default=None,
            )
            for v in coverages
        },
        max_coverage_at_risk={
            v: max(
                (r["coverage"] for r in points if r["selective_error"] <= v),
                default=None,
            )
            for v in risks
        },
    )
