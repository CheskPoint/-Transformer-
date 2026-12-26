"""CPU runner. The atomic last checkpoint is the commit point for an epoch."""
import copy
import hashlib
import json
import random
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

from .checkpoint import restore_checkpoint, save_checkpoint
from .io_utils import atomic_write, sha256_file, write_csv, write_json
from .metrics import classification_metrics
from .models import GroceryClassifier
from .smoke_data import frozen_data
from .smoke_train import check_parameters, epoch
from .smoke_verify import evaluate, restore_rng, rng_state
from .transforms import PreprocessSpec


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def publish(path, data):
    raw = json.dumps(data, indent=2, allow_nan=False).encode()
    atomic_write(path, lambda f: f.write(raw))


def order(n, seed, number):
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed*10000+number)).tolist()


def best(history):
    return max(history, key=lambda row: row["val_accuracy"])["epoch"]


def fingerprint(items):
    h = hashlib.sha256()
    for name, value in items:
        h.update(name.encode())
        h.update(value.detach().numpy().tobytes())
    return h.hexdigest()


def paired_state(model):
    return dict(fine=fingerprint(model.fine_head.state_dict().items()),
                backbone=fingerprint(model.backbone.state_dict().items()),
                trainable=[k for k, p in model.backbone.named_parameters() if p.requires_grad])


def sync(directory, history):
    if best(history) == len(history):
        with (directory/"last.pt").open("rb") as f:
            atomic_write(directory/"best.pt", lambda dst: shutil.copyfileobj(f, dst))
    write_csv(directory/"epoch_log.csv", history[0].keys(), history)


def train(root, data, identity, stop_after=None):
    start = perf_counter()
    cfg = identity["config"]
    name, seed = identity["model"], cfg["seed"]
    directory = root / name / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    done, last = directory/"complete.json", directory/"last.pt"
    if done.exists():
        record = read(done)
        assert record["identity"] == identity
        assert all(sha256_file(directory/k) == v for k, v in record["hashes"].items())
        print("skip verified", name, seed)
        return
    labels = data["train"].labels
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = GroceryClassifier(name, labels, Path("data/weights"), seed, unfreeze_blocks=cfg["unfreeze_blocks"])
    assert model.preprocess == PreprocessSpec()
    initial = copy.deepcopy(model.state_dict())
    pair = paired_state(model)
    if name == "M5":
        assert pair == read(root/"M4"/str(seed)/"initial.json")
    write_json(directory/"initial.json", pair)
    write_json(directory/"config.json", identity)
    if name in cfg["online_only"]:
        datasets = data
    else:
        datasets, cache = frozen_data(model, data, root, cfg, show_progress=True)
        if not (directory/"cache.json").exists():
            write_json(directory/"cache.json", cache)
        print(name, seed, "cache", {k: v.get("extract_s", "reuse") for k,v in cache.items()})
    history = []
    if last.exists():
        model, state = restore_checkpoint(last, labels, expected_identity=identity, device=torch.device("cpu"))
        history = state["progress"]["history"]
        sync(directory, history)
        print("resume", name, seed, len(history))
    opt = torch.optim.AdamW(model.optim_groups(cfg["head_lr"], cfg["backbone_lr"]),
                            weight_decay=cfg["weight_decay"], betas=tuple(cfg["betas"]), eps=cfg["eps"])
    if history:
        opt.load_state_dict(state["optimizer"])
        restore_rng(state["progress"]["rng"])
        del state
    else:
        torch.manual_seed(seed)
    val_ids = [r["sample_id"] for r in data["val"].records]
    for number in range(len(history)+1, cfg["epochs"]+1):
        indices = order(len(data["train"]), seed, number)
        train_set = torch.utils.data.Subset(datasets["train"], indices)
        row = dict(epoch=number, head_lr=opt.param_groups[0]["lr"],
                   backbone_lr=opt.param_groups[1]["lr"] if len(opt.param_groups)>1 else 0)
        for split, ds, optimizer in (("train", train_set, opt), ("val", datasets["val"], None)):
            stats, batches, ids, outputs = epoch(model, ds, labels, cfg, optimizer)
            if split == "train":
                assert ids == [data["train"].records[i]["sample_id"] for i in indices]
                row["order_sha256"] = hashlib.sha256("".join(ids).encode()).hexdigest()
            else:
                assert ids == val_ids
            row.update({split+"_"+k: v for k,v in stats.items()})
            for level, y, probs in zip(("fine","coarse"), outputs[:2], outputs[2:4]):
                scores, _ = classification_metrics(y.numpy(), probs.argmax(1).numpy(), probs.shape[1])
                for k in ("accuracy", "macro_f1"):
                    row[f"{split}_{level}_{k}"] = scores[k]
            write_csv(directory/f"{split}_{number:02}.csv", batches[0].keys(), batches)
        history.append(row)
        checks = check_parameters(model, initial, opt, number*row["train_batches"])
        row["process_peak_wset"] = psutil.Process().memory_info().peak_wset
        progress = dict(epoch=number, best_epoch=best(history), best_val_accuracy=max(
            r["val_accuracy"] for r in history), history=history, rng=rng_state(), checks=checks)
        save_checkpoint(last, model, identity=identity, progress=progress, optimizer=opt)
        sync(directory, history)
        print(name, seed, number, "loss %.5f/%.5f acc %.4f/%.4f time %.2fs best %d" % (
            row["train_loss"], row["val_loss"], row["train_accuracy"], row["val_accuracy"],
            row["train_seconds"]+row["val_seconds"], best(history)), flush=True)
        if number == stop_after:
            return
    winner, saved = restore_checkpoint(directory/"best.pt", labels, expected_identity=identity,
                                       device=torch.device("cpu"))
    assert saved["progress"]["epoch"] == best(history)
    stats, _, ids, output = epoch(winner, datasets["val"], labels, cfg)
    assert ids == val_ids and stats["accuracy"] == history[best(history)-1]["val_accuracy"]
    evaluate(directory, data["val"], output)
    atomic_write(directory/"weights.pt", lambda f: torch.save(winner.state_dict(), f))
    write_json(directory/"updates.json", saved["progress"]["checks"])
    paths = [p for p in directory.iterdir() if p.suffix in (".csv", ".pt", ".json") and p != done]
    publish(done, dict(identity=identity, counts=winner.parameter_counts(), best_epoch=best(history),
                       hashes={p.name: sha256_file(p) for p in paths}, invocation_s=perf_counter()-start,
                       peak_wset=psutil.Process().memory_info().peak_wset))
    print("completed", name, seed, flush=True)
