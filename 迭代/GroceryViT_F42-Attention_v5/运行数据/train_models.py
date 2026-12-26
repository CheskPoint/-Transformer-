"""Retrain the recognition models and run the predeclared official-test comparisons."""

import argparse
import csv
import json
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = next(p for p in Path(__file__).resolve().parents if (p / "restore_data.py").is_file())
V2 = ROOT / "迭代/GroceryViT_原始识别工程_v1"
V3 = ROOT / "迭代/GroceryViT_V3.1核心实验_v3.1"
V32 = ROOT / "迭代/GroceryViT_V3.2核心工程_v3.2"
DATA = ROOT / "迭代/共用数据/GroceryStoreDataset-master" / "dataset"
CACHE = V32 / "runs32" / "Stage4_full"
DINO = V3 / "weights" / "vit_small_patch14_dinov2.lvd142m.safetensors"
DEIT = V2 / "data" / "weights" / "deit-tiny-fb-in1k.safetensors"
EPOCHS, SEED, TEST_RATE = 25, 42, "0.001"
RATES = ("0.0003", TEST_RATE, "0.003")
P4 = ("M1", "M2", "M3", "M4", "M5")
POOLS = {"F42": "mean", "F42-CLS": "cls", "F42-Attention": "attention"}
V3_MODELS = (*POOLS, "F1", "DeiT-A42")
LOCAL = ("SingleAttention", "SingleAttention+Melon")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def command(cwd, *args):
    argv = [sys.executable, "-u", *map(str, args)]
    print(subprocess.list2cmdline(argv), flush=True)
    subprocess.run(argv, cwd=cwd, check=True)


def attention_check(batch):
    print("正在启动多头注意力自检。首次加载 PyTorch 需要等待，完成后将自动开始训练。", flush=True)
    pending = batch / "attention-check.pending.xml"
    command(V2, "-m", "pytest", "-q", "-s", "-o", "junit_logging=all", "tests/test_attention.py",
            f"--junitxml={pending}")
    pending.replace(batch / "attention-check.xml")
    print("多头注意力自检通过，开始批量训练。", flush=True)


def resolved_plan(jobs):
    # Saved plans may have been recorded in the original Windows workspace.
    normalized = []
    for job in jobs:
        path = Path(job["output"])
        parts = str(path).replace("\\", "/").split("/")
        if "course-retrain-25ep" in parts:
            pos = parts.index("course-retrain-25ep")
            path = Path(__file__).resolve().parent.joinpath(*parts[pos:])
        normalized.append(dict(job, output=str(path.resolve())))
    return normalized


def plan(batch):
    return [
        dict(method=method, head_lr=rate, epochs=EPOCHS, early_stopping=False, seed=SEED,
             official_test=rate == TEST_RATE,
             output=str(batch / f"lr-{rate}" / method / str(SEED)
                        if method in P4 else batch / f"lr-{rate}" / method))
        for rate in RATES for method in (*P4, *V3_MODELS, *LOCAL)
    ]


def p4(root, rate, test=False):
    arguments = ["-m", "scripts.p4_train", "--output-dir", root, "--data-root", DATA,
                 "--epochs", EPOCHS, "--head-lr", rate, "--seed", SEED]
    if test:
        arguments.append("--test")
    command(V2, *arguments)


def v3(group, name, rate):
    dest = group / name
    if (dest / "locked.json").is_file():
        return
    options = []
    if name in POOLS:
        config = V3 / "configs" / "V3-F.json"
        options = ["--weights", DINO, "--pool", POOLS[name]]
    elif name == "DeiT-A42":
        config = V3 / "configs" / "V3-A.json"
        options = ["--weights", DEIT]
    else:
        base = group / "F42"
        overrides = read(V3 / "configs" / "V3-F1.json")
        overrides.update(init_run=str(base), init_sha=read(base / "locked.json")["checkpoint_sha256"])
        config = group / "F1-config.json"
        write_json(config, overrides)
    if dest.exists():
        if not (dest / "last.pt").is_file():
            raise FileExistsError(f"Incomplete first epoch, with no checkpoint in {dest}. Rename this directory before retrying.")
        options.append("--resume")
    command(V3, "main.py", "--device", "cpu", "train", "--data", DATA, "--config", config,
            "--out", dest, "--seed", SEED, "--epochs", EPOCHS, "--patience", 0,
            "--head-lr", rate, *options)


def stage4(group, rate):
    single, melon = (group / name for name in LOCAL)
    common = ["--cache", CACHE, "--f42-run", group / "F42", "--seed", SEED,
              "--epochs", EPOCHS, "--head-lr", rate, "--confirm-cost"]
    if not single.exists():
        run_local(single, "fit", "--variant", "SingleAttention", "--patience", 0, *common)
    if not melon.exists():
        run_local(melon, "experts", "--melon-only", "--base", single, *common)


def run_local(dest, *arguments):
    work = Path(tempfile.mkdtemp(prefix=f".{dest.name}-", dir=dest.parent))
    pending = work / "output"
    command(V32, "stage4.py", *arguments, "--out", pending)
    pending.rename(dest)
    work.rmdir()


def history_at(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if [int(row["epoch"]) for row in rows] != list(range(1, EPOCHS + 1)):
        raise ValueError(f"Expected {EPOCHS} completed epochs in {path}")
    return rows


def summarize_validation(batch, jobs):
    records = []
    for job in jobs:
        name, dest = job["method"], Path(job["output"])
        if name in P4:
            history = history_at(dest / "epoch_log.csv")
            result = read(dest / "complete.json")
            epoch = result["best_epoch"]
            accuracy = float(history[epoch - 1]["val_fine_accuracy"])
        elif name == LOCAL[1]:
            history_at(dest / "Melon_history.csv")
            epoch = EPOCHS
            result = read(dest / "Melon-1.0" / "results.json")
            accuracy = next(row["fine_accuracy"] for row in result if row["mode"] == "raw")
        else:
            history = history_at(dest / "history.csv")
            metric = "val_acc" if name == LOCAL[0] else "val_fine_accuracy"
            selected = max(history, key=lambda row: float(row[metric]))
            epoch, accuracy = int(selected["epoch"]), float(selected[metric])
        records.append(dict(**job, evaluated_epoch=epoch, val_fine_accuracy=accuracy))
    write_csv(batch / "validation.csv", records)


def curves(batch, group):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    comparisons = (
        ("CNN vs ViT", ("M1", "M2")),
        ("Frozen vs last-block fine-tuning", ("M2", "M5")),
        ("F42 pooling", tuple(POOLS)),
    )
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), layout="constrained")
    for (title, methods), (acc_ax, loss_ax) in zip(comparisons, axes):
        for method in methods:
            history = (group / method / str(SEED) / "epoch_log.csv" if method in P4
                       else group / method / "history.csv")
            rows = history_at(history)
            step = [int(row["epoch"]) for row in rows]
            metric = "val_accuracy" if method in P4 else "val_fine_accuracy"
            acc_ax.plot(step, [float(row[metric]) for row in rows], label=method)
            loss_ax.plot(step, [float(row["val_loss"]) for row in rows], label=method)
        acc_ax.set(xlabel="Epoch", ylabel="Validation fine accuracy", title=title)
        loss_ax.set(xlabel="Epoch", ylabel="Validation loss")
        acc_ax.legend()
        loss_ax.legend()
    fig.savefig(batch / "control-training-curves.png", dpi=160)
    plt.close(fig)


def evaluate(batch):
    group = batch / f"lr-{TEST_RATE}"
    p4(group, TEST_RATE, test=True)
    for name in V3_MODELS:
        if not (group / name / "test" / "metrics.json").is_file():
            command(V3, "main.py", "--device", "cpu", "evaluate", "--data", DATA,
                    "--run", group / name, "--split", "test")
    local_test = group / "Local-test"
    if not local_test.exists():
        run_local(local_test, "test", "--cache", CACHE, "--f42-run", group / "F42",
                  "--base", group / LOCAL[0], "--expert", group / LOCAL[1])

    results = []
    for name in (*P4, *V3_MODELS, *LOCAL):
        if name in P4:
            dest = group / name / str(SEED) / "test"
            fine = read(dest / "metrics.json")["fine"]
            f1 = fine["macro_f1"]
            parameters = read(dest / "run.json")["parameters"]["total"]
        else:
            dest = local_test / name if name in LOCAL else group / name / "test"
            result = read(dest / "metrics.json")
            fine = result["raw"]["fine"]
            f1 = fine["f1_macro_present"]
            parameters = result["performance"]["parameters"]
        results.append(dict(method=name, seed=SEED, head_lr=TEST_RATE,
                            fine_accuracy=fine["accuracy"], fine_macro_f1=f1, parameters=parameters,
                            predictions=str((dest / "predictions.csv").relative_to(batch))))
    write_csv(batch / "official-test.csv", results)
    curves(batch, group)
    with (group / "F42" / "test" / "predictions.csv").open(encoding="utf-8-sig", newline="") as file:
        errors = [row for row in csv.DictReader(file) if row["true_fine"] != row["raw_fine_candidate"]]
    ranked = sorted(errors, key=lambda item: -float(item["raw_fine_confidence"]))
    representatives = {}
    for row in ranked:
        representatives.setdefault(row["true_fine"], row)
    samples = list(representatives.values())[:3]
    if len(samples) < 3:
        samples.extend([row for row in ranked if row not in samples][:3 - len(samples)])
    if samples:
        write_csv(batch / "failure-case-candidates.csv", samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Show all jobs without running anything")
    parser.add_argument("--tag", default="course-retrain-25ep", help="Name the batch output directory")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.tag):
        parser.error("tag must contain only letters, digits, hyphens and underscores")
    batch = ROOT / "迭代" / "GroceryViT_F42-Attention_v5" / "运行数据" / args.tag
    jobs = plan(batch)
    if args.plan:
        for job in jobs:
            print(f"{job['method']:<23} lr={job['head_lr']:<6} epochs={job['epochs']} seed={job['seed']}"
                  f" test={'yes' if job['official_test'] else 'no'}  {job['output']}")
        print(f"{len(jobs)} training jobs. Official test is predeclared at head LR {TEST_RATE}.")
        return

    for path in (DINO, DEIT, V2 / "data" / "weights" / "resnet18-f37072fd.pth", CACHE / "key.json",
                 *(DATA / f"{split}.txt" for split in ("train", "val", "test"))):
        if not path.is_file():
            raise FileNotFoundError(path)
    batch.mkdir(exist_ok=True)
    receipt = batch / "plan.json"
    if receipt.exists() and resolved_plan(read(receipt)) != resolved_plan(jobs):
        raise ValueError("Saved plan differs. Use a new --tag.")
    if not receipt.exists():
        write_json(receipt, jobs)
    attention_check(batch)
    for rate in RATES:
        group = batch / f"lr-{rate}"
        p4(group, rate)
        for name in V3_MODELS:
            v3(group, name, rate)
        stage4(group, rate)
    summarize_validation(batch, jobs)
    evaluate(batch)
    print(f"Training and official test results: {batch}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("运行已中断。已保存的结果和检查点仍在原目录，重新执行同一命令可继续。", file=sys.stderr)
        raise SystemExit(130) from None
    except subprocess.CalledProcessError as error:
        windows_interrupt = (0xC000013A, -1073741510)
        if error.returncode == -signal.SIGINT or error.returncode in windows_interrupt:
            print("运行已中断。已保存的结果和检查点仍在原目录，重新执行同一命令可继续。", file=sys.stderr)
            raise SystemExit(130) from None
        print(f"子程序退出，退出码 {error.returncode}。详细信息见上方输出。", file=sys.stderr)
        raise SystemExit(1) from None
