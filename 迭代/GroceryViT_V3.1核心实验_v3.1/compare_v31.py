"""Compare saved calibrated metrics without running inference."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def summary(run, split):
    if split == "val":
        result = read(run / "val_metrics.json")
        stats = read(run / "locked.json")["validation_stats"]
        samples = read(run / "manifest.json")["val"]
    else:
        result = read(run / split / "metrics.json")
        stats = result["selective"]
        samples = read(run / split / "manifest.json")
    fine = result["calibrated"]["fine"]
    if stats["n"] != len(samples) or fine["support"] != len(samples):
        raise ValueError(f"Sample count mismatch in {run}")
    correct = stats.get("fine_correct_coverage")
    if correct is None:
        correct = (stats["fine_acc"] or 0) * stats["fine_n"] / stats["n"]
    return samples, (fine["accuracy"], fine["f1_macro_present"], correct,
                     stats["wrong_rate"], stats["coverage"], stats["correct_output_rate"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--split", choices=["val", "extra_test", "web_test"], default="val")
    args = parser.parse_args()
    reference = None
    print(args.split, "  FineAcc  MacroF1(present)  FineCorrectCoverage  WrongRate  Coverage  CorrectOutputRate")
    for run in args.runs:
        samples, values = summary(run, args.split)
        if reference is not None and samples != reference:
            raise ValueError("Different samples or labels")
        reference = samples
        print(run.name, len(samples), *(f"{value:.2%}" for value in values))
