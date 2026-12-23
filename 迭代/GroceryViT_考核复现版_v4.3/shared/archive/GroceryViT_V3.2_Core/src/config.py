import hashlib
import json
from pathlib import Path

from .data import preprocessing, sha
from .model import MODELS, Grocery

BASE = Path(__file__).resolve().parents[1] / "configs" / "V2-Repro.json"


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def config(path=None, **overrides):
    defaults = json.loads(BASE.read_text(encoding="utf8"))
    cfg = dict(defaults, legacy_floor=False)
    if path:
        cfg.update(json.loads(Path(path).read_text(encoding="utf-8-sig")))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if cfg.get("v32"):
        from .options import DEFAULTS

        defaults.update(DEFAULTS)
        cfg = {**defaults, **cfg}
    if "init_run" in cfg:
        defaults.update(init_run=None, init_sha=None)
        if (
            not cfg["init_run"]
            or not cfg.get("init_sha")
            or any(cfg[k] for k in ("weights", "scratch", "allow_download"))
        ):
            raise ValueError("完整模型初始化需要来源目录和哈希，不能混用其他权重来源")
    if set(cfg) != set(defaults):
        raise ValueError("配置项错误 " + str(set(cfg) - set(defaults)))
    for k, options in {
        "arch": [*MODELS, "resnet"],
        "mode": ["hier", "single", "flat", "dual"],
        "pool": ["cls", "mean", "attention"] + (["multi"] if cfg.get("v32") else []),
        "augment": ["none", "moderate", "original"],
        "tta": ["single_view", "adaptive_tta", "fixed_tta"],
        "calibration": ["grid", "nll", "raw"]
        + (["weighted", "separate"] if cfg.get("v32") else []),
    }.items():
        if cfg[k] not in options:
            raise ValueError(k)
    if cfg["cache"] and (
        cfg["unfreeze"]
        or cfg["progressive"]
        or cfg["augment"] != "none"
        or cfg["mixup"]
    ):
        raise ValueError("缓存只支持固定冻结、无随机增强、无图像 Mixup")
    if cfg["progressive"] and (
        cfg["unfreeze"] != 2 or not 1 < cfg["stages"][0] < cfg["stages"][1]
    ):
        raise ValueError("解冻阶段错误")
    if cfg["weights"] and cfg["scratch"]:
        raise ValueError("权重冲突")
    if cfg["hard"] and cfg["mixup"]:
        raise ValueError("难例逐样本统计要求关闭 Mixup")
    if (
        min(cfg["epochs"], cfg["batch"], cfg["min_support"]) < 1
        or not 0 <= cfg["warmup"] < cfg["epochs"]
        or cfg["cap"] < 1
    ):
        raise ValueError("训练配置错误")
    for k in (
        "smooth",
        "dropout",
        "target",
        "wilson_floor",
        "margin",
        "agreement",
        "trigger",
    ):
        if not 0 <= cfg[k] <= 1:
            raise ValueError(k)
    for k in (
        "aux",
        "projection",
        "lr",
        "head_lr",
        "weight_decay",
        "clip",
        "mixup",
        "entropy",
        "error_cost",
        "patience",
    ):
        if cfg[k] < 0:
            raise ValueError(k)
    cfg["spec"] = preprocessing(cfg["arch"])
    if cfg.get("v32"):
        from .options import validate

        validate(cfg)
    cfg["source"] = MODELS.get(cfg["arch"], "resnet18")
    cfg["weights_sha"] = sha(cfg["weights"]) if cfg["weights"] else None
    return cfg


def build(meta, cfg, init=False):
    if cfg.get("v32") and any(i >= len(meta["parents"]) for i in cfg["flip_ids"]):
        raise ValueError("flip_ids")
    if init and cfg.get("init_run"):
        import torch

        root = Path(cfg["init_run"])
        lock = json.loads((root / "locked.json").read_text(encoding="utf-8-sig"))
        path = root / "best.pt"
        if not sha(path) == cfg["init_sha"] == lock["checkpoint_sha256"]:
            raise ValueError("初始化权重校验失败")
        ck = torch.load(path, weights_only=True, map_location="cpu")
        src = ck["config"]
        if digest(src) != lock["config_sha256"] or ck["meta"] != meta:
            raise ValueError("来源配置或标签不匹配")
        for key in ("source", "arch", "spec", "mode", "pool", "projection"):
            if src[key] != cfg[key]:
                raise ValueError("来源模型不匹配 " + key)
        model = build(meta, cfg)
        model.load_state_dict(ck["model"], strict=True)
        return model
    if init and not cfg["scratch"] and not cfg["weights"] and not cfg["allow_download"]:
        raise ValueError(
            "请显式提供 --weights 本地文件，或 --allow-download 允许 timm 获取预训练权重"
        )
    if cfg["source"] != MODELS.get(cfg["arch"], "resnet18"):
        raise ValueError("模型配置不匹配")
    return Grocery(
        cfg["arch"],
        cfg["mode"],
        meta["parents"],
        len(meta["coarse_ids"]),
        cfg["unfreeze"],
        init and not cfg["scratch"],
        cfg["pool"],
        cfg["projection"],
        cfg["dropout"],
        cfg["smooth"],
        cfg["aux"],
        cfg["weights"] if init else None,
        cfg["legacy_floor"],
        cfg if cfg.get("v32") else None,
    )
