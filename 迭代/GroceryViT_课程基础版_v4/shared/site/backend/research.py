import csv
from functools import lru_cache
from model_registry.service import V2 as BASE, history as runs


def data(path):
    with (BASE / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=15)
def report(key):
    r = runs[key]
    m = r["model"]

    def select(path, **kwargs):
        return [
            v
            for v in data("results/" + path + ".csv")
            if v["model"] == m and all(v[k] == x for k, x in kwargs.items())
        ]

    def summary(name):
        return select("p5/" + name + "_summary", split="test")

    def matrix(level):
        with (BASE / f"results/p5/test/{key}_raw_{level}.csv").open() as f:
            return [[int(n) for n in row] for row in csv.reader(f)]

    s4 = [
        v
        for v in data("results/p5/strategies.csv")
        if v["split"] == "test" and v["strategy"] == "S4"
    ]
    target = sum(
        min(int(v["n_f"]), int(v["n_c"])) >= 30
        and min(float(v["fine_acc"]), float(v["coarse_acc"])) >= 0.95
        for v in s4
    )
    return dict(
        target=target,
        runs=len(s4),
        key=key,
        epoch=r["best_epoch"],
        training=data(r["directory"] + "/epoch_log.csv"),
        accuracy=[
            v
            for v in data("results/p5/classification_summary.csv")
            if v["split"] == "test" and v["stage"] == "raw"
        ],
        speed=select("p6/speed/efficiency", seed=str(r["seed"]))[0],
        calibration=summary("calibration"),
        strategies=summary("strategies"),
        robust=select("p6/classification_summary"),
        fine=matrix("fine"),
        coarse=matrix("coarse"),
        cases=select("p6/cases/evidence", seed=str(r["seed"])),
        sources=[
            r["directory"] + "/epoch_log.csv",
            "results/p5/test/" + key + "_raw_*.csv",
            "results/p5/strategies.csv",
            "results/p5/{classification,strategies,calibration}_summary.csv",
            "results/p6/classification_summary.csv",
            "results/p6/speed/efficiency.csv",
            "results/p6/cases/evidence.csv",
        ],
    )
