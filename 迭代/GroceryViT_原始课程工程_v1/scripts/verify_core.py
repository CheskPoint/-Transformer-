import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
from torch.utils.data import Subset
import yaml

from src.checkpoint import restore_checkpoint, save_checkpoint
from src.dataset import GroceryDataset, load_audited_manifest, make_loader
from src.feature_cache import cache_key, load_features, save_features
from src.hierarchy import class_probabilities
from src.io_utils import sha256_file, write_json
from src.losses import classification_loss
from src.models import GroceryClassifier, MODEL_IDS
from src.transforms import build_transform


def timed(function, warmup, repetitions, device):
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        function()
    synchronize()
    elapsed = []
    for _ in range(repetitions):
        start = perf_counter()
        function()
        synchronize()
        elapsed.append((perf_counter() - start) * 1000)
    return elapsed


def check_backward(model, images, fine, coarse, num_coarse, parents, lambda_coarse):
    model.train()
    train_modules = {id(child) for layer in model.unfrozen_modules() for child in layer.modules()}
    for name, module in model.backbone.named_modules():
        if module.training != (id(module) in train_modules):
            raise RuntimeError(f"{model.model_id} invalid training mode for backbone module {name!r}")
    features = model.extract_features(images)
    output = model.classify_features(features)
    expect = ((len(images), model.feature_dim), (len(images), model.fine_head.out_features))
    if (tuple(features.shape), tuple(output.fine_logits.shape)) != expect:
        raise RuntimeError(f"Unexpected feature or fine-logit shape for {model.model_id}")
    if model.coarse_head is not None and output.coarse_logits.shape != (len(images), num_coarse):
        raise RuntimeError(f"Unexpected coarse-logit shape for {model.model_id}")
    p_f, q_c = class_probabilities(output, parents, num_coarse)
    for probs in (p_f, q_c):
        torch.testing.assert_close(probs.sum(dim=1), torch.ones(len(images), device=images.device))
    loss, components = classification_loss(output, fine, coarse, lambda_coarse)
    loss.backward()
    gradients = {}
    for prefix, module in (("fine_head", model.fine_head), ("coarse_head", model.coarse_head),
                           ("backbone", model.backbone)):
        if module is None:
            continue
        parameters = list(module.parameters())
        active = [parameter.grad for parameter in parameters if parameter.grad is not None]
        if len(active) != sum(parameter.requires_grad for parameter in parameters):
            raise RuntimeError(f"{model.model_id} gradient coverage mismatch for {prefix}")
        for gradient in active:
            if not torch.isfinite(gradient).all():
                raise RuntimeError(f"{model.model_id} nonfinite gradient for {prefix}")
        gradients[prefix] = {"parameter_tensors_with_grad": len(active),
                             "max_abs": max((grad.abs().max().item() for grad in active), default=None)}
        if active and gradients[prefix]["max_abs"] == 0:
            raise RuntimeError(f"{model.model_id} zero gradients for {prefix}")
    model.zero_grad(set_to_none=True)
    return {"features": list(features.shape), "fine_logits": list(output.fine_logits.shape),
            "coarse_logits": None if output.coarse_logits is None else list(output.coarse_logits.shape),
            "backbone_grad_enabled_modules": [name for name, submodule in model.backbone.named_children()
                                              if any(p.requires_grad for p in submodule.parameters())],
            "backbone_train_mode_submodules": [name for name, layer in model.backbone.named_modules()
                                               if layer.training],
            "loss": loss.item(), "loss_parts": {key: value.item() for key, value in components.items()},
            "gradients": gradients}


def check_checkpoint(model, labels, audit, output, images, device):
    identity = {"stage": "P2_structure_check", "model": model.model_id,
                "manifest_sha256": audit["manifest_sha256"], "labels_sha256": audit["labels_sha256"]}
    checkpoint = output / "m3_p2_pretrained_backbone_untrained_heads.pt"
    save_checkpoint(checkpoint, model, identity=identity, progress={"optimizer_steps": 0})
    restored, payload = restore_checkpoint(checkpoint, labels, expected_identity=identity, device=device)
    model.eval()
    restored.eval()
    with torch.inference_mode():
        before, after = model(images), restored(images)
    differences = {}
    for name in ("fine_logits", "coarse_logits"):
        original, reloaded = getattr(before, name), getattr(after, name)
        torch.testing.assert_close(original, reloaded, rtol=0, atol=0)
        differences[name] = (original - reloaded).abs().max().item()
    return {"file": checkpoint.name, "bytes": checkpoint.stat().st_size, "sha256": sha256_file(checkpoint),
            "max_abs_diff": differences, "progress": payload["progress"]}


def distinct_fine_indices(dataset: GroceryDataset, count: int) -> list[int]:
    first_by_class = {}
    for index, row in enumerate(dataset.records):
        first_by_class.setdefault(row["fine_idx"], index)
    if len(first_by_class) < count:
        raise ValueError(f"Need at least {count} fine classes in train for this verification batch")
    return list(first_by_class.values())[:count]


def check_shared_feature_cache(model, dataset, subset, batch, audit, images, device, output):
    # The P2 cache is restricted to a dedicated directory and two train images.
    model.eval()
    key = cache_key(model, audit, "train", device)
    records = [dataset.records[index] for index in subset.indices[:2]]
    directory = output / "two_train_images_feature_cache"
    with torch.no_grad():
        live = model.extract_features(images[:2])
    if model.model_id == "M2":
        path = save_features(directory, key, records, live, batch["sample_id"][:2],
                             batch["fine_idx"][:2], batch["coarse_idx"][:2])
    else:
        path = directory / key.filename()
    cached = load_features(directory, key, records)["features"].to(device)
    torch.testing.assert_close(live, cached, rtol=0, atol=0)
    with torch.inference_mode():
        direct, reused = model.classify_features(live), model.classify_features(cached)
    torch.testing.assert_close(direct.fine_logits, reused.fine_logits, rtol=0, atol=0)
    if direct.coarse_logits is not None:
        torch.testing.assert_close(direct.coarse_logits, reused.coarse_logits, rtol=0, atol=0)
    return {"file": path.relative_to(output).as_posix(), "samples": len(records),
            "sample_ids": batch["sample_id"][:2], "feature_max_abs_diff": (live - cached).abs().max().item(),
            "fine_logit_max_abs_diff": (direct.fine_logits - reused.fine_logits).abs().max().item()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/p2_core.yaml"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, default=Path("data/weights"))
    parser.add_argument("--output-dir", type=Path, required=True)
    for name in ("threads", "workers", "seed", "batch-size"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for key in ("threads", "workers", "seed", "batch_size", "device"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if config["batch_size"] < 2 or config["threads"] < 1 or config["repetitions"] < 1 or config["warmup"] < 0:
        parser.error("Require batch size >= 2, threads and repetitions >= 1, warmup >= 0")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device(config["device"])
    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["seed"])
    audit, labels = load_audited_manifest(args.audit_dir)
    parents = torch.tensor(labels["fine_to_coarse"], device=device)
    num_coarse = len(labels["coarse_classes"])
    report = {"stage": "P2_core_no_optimizer_step", "recorded_utc": datetime.now(timezone.utc).isoformat(),
              "command": [sys.executable, "-m", "scripts.verify_core", *sys.argv[1:]],
              "config": config, "config_sha256": sha256_file(args.config), "split": "train",
              "manifest_sha256": audit["manifest_sha256"], "labels_sha256": audit["labels_sha256"],
              "models": {}}
    fine_reference = None
    for model_id in MODEL_IDS[:4]:
        print(f"{model_id}: loading verified pretrained backbone", flush=True)
        model = GroceryClassifier(model_id, labels, args.weights_dir, config["seed"],
                                  unfreeze_blocks=config["unfreeze_blocks"]).to(device)
        dataset = GroceryDataset(args.data_root, args.audit_dir, "train", build_transform(model.preprocess))
        subset = Subset(dataset, distinct_fine_indices(dataset, config["batch_size"]))
        loader = make_loader(subset, batch_size=config["batch_size"], seed=config["seed"], workers=config["workers"])
        batch = next(iter(loader))
        images = batch["image"].to(device)
        fine, coarse = batch["fine_idx"].to(device), batch["coarse_idx"].to(device)
        row = {"parameter_counts": model.parameter_counts(), "pretrained_sha256": model.weight_sha256,
               "preprocessing": model.preprocess.as_dict(), "sample_ids": batch["sample_id"],
               "backward_two_train_images": check_backward(model, images[:2], fine[:2], coarse[:2],
                                                            num_coarse, parents, config["lambda_coarse"])}
        if model_id == "M2":
            fine_reference = {key: value.detach().clone() for key, value in model.fine_head.state_dict().items()}
        if model_id in ("M2", "M3"):
            row["verified_sample_feature_cache"] = check_shared_feature_cache(
                model, dataset, subset, batch, audit, images, device, args.output_dir)
        if model_id in ("M3", "M4"):
            for key, value in model.fine_head.state_dict().items():
                torch.testing.assert_close(value, fine_reference[key], rtol=0, atol=0)
            row["fine_head_initialization_matches_m2"] = True
        if model_id == "M3":
            row["checkpoint_round_trip"] = check_checkpoint(model, labels, audit, args.output_dir, images[:2], device)
        if model_id in ("M1", "M2"):
            model.eval()
            row["timing_ms"] = {}
            for batch_size in (1, len(images)):
                settings = (config["warmup"], config["repetitions"], device)
                with torch.inference_mode():
                    forward = timed(lambda: model(images[:batch_size]), *settings)
                preprocessing = timed(lambda: [subset[index] for index in range(batch_size)],
                                      *settings)
                row["timing_ms"][str(batch_size)] = {
                    "in_memory_full_model_forward": forward, "local_read_audit_hash_and_preprocess": preprocessing,
                    "forward_median": median(forward), "preprocessing_median": median(preprocessing),
                }
            timing = row["timing_ms"][str(config["batch_size"])]
            num_batches = sum(math.ceil(audit["splits"][split]["valid"] / config["batch_size"])
                              for split in ("train", "val"))
            row["rough_train_val_feature_extraction_seconds"] = num_batches * (
                timing["forward_median"] + timing["preprocessing_median"]) / 1000
            row["train_val_float32_feature_bytes"] = (
                sum(audit["splits"][split]["valid"] for split in ("train", "val")) * model.feature_dim * 4
            )
        print(f"{model_id}: parameters {row['parameter_counts']}, "
              f"features {row['backward_two_train_images']['features']}, finite backward passed", flush=True)
        report["models"][model_id] = row
    write_json(args.output_dir / "core_verification.json", report)
    print(f"P2 verification record: {args.output_dir / 'core_verification.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
