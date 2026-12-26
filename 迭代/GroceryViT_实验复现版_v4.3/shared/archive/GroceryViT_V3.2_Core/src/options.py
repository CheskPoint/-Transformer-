import math

DEFAULTS = dict(
    v32=True,
    utility=False,
    wf=1.0,
    wc=0.5,
    fine_target=0.9,
    coarse_target=0.9,
    min_coverage=0.0,
    max_wrong=1.0,
    min_fine=0.0,
    singleton=False,
    beta=1.0,
    cal_split="val",
    bootstrap=0,
    folds=0,
    branch="classifier_only",
    k=5,
    parent_top=0,
    vote="temperature",
    knn_temp=0.1,
    prototypes=1,
    proto_weight=0.0,
    alpha=0.2,
    conflict="ignore",
    ood={},
    views=1,
    half=False,
    shard=32,
    migrate=None,
    fine_head="linear",
    coarse_head="linear",
    scale=32,
    centers=2,
    angle=0.1,
    sibling=0.0,
    sibling_margin=0.1,
    supcon=0.0,
    queries=4,
    heads=4,
    position=False,
    diversity=0.0,
    bottleneck=0,
    residual=True,
    normalize=False,
    aspect="resize",
    size=518,
    crop=False,
    flip_ids=[],
    mix="none",
    mix_alpha=0.2,
    balanced=False,
    oof_run=None,
    ema=0.0,
    rank=0,
    lora_blocks=2,
    lora_alpha=8,
    lora_drop=0.05,
    geometric=False,
    tta_views=["letterbox", "zoom"],
    triggers=["confidence", "hierarchy"],
    trigger_margin=0.1,
    trigger_entropy=0.6,
    trigger_distance=0.4,
    domain=False,
    final_pending=False,
)


def validate(c):
    for key, val in DEFAULTS.items():
        if (
            val is not None
            and not isinstance(c[key], type(val))
            and not (type(val) == float and type(c[key]) == int)
        ):
            raise ValueError(key)
        if type(val) == int and type(c[key]) != int:
            raise ValueError(key)
    for key, allowed in dict(
        arch=["dinov2"],
        mode=["hier"],
        cal_split=["val", "calibration", "extra_val"],
        branch=[
            "classifier_only",
            "knn_only",
            "hier_knn",
            "hier_fusion",
            "prototype_only",
            "probability_fusion",
            "evidence_gate",
        ],
        vote=["uniform", "temperature", "cosine"],
        conflict=["ignore", "fallback", "reject"],
        fine_head=["linear", "cosine", "arc"],
        coarse_head=["linear", "cosine"],
        aspect=["resize", "letterbox", "center"],
        size=[224, 336, 518],
        mix=["none", "image", "cutmix", "manifold"],
        prototypes=[1, 2, 3],
    ).items():
        if c[key] not in allowed:
            raise ValueError(key)
    for key in [
        "fine_target",
        "coarse_target",
        "min_coverage",
        "max_wrong",
        "min_fine",
        "trigger_margin",
        "trigger_entropy",
        "entropy",
    ]:
        if not 0 <= c[key] <= 1:
            raise ValueError(key)
    for key in [
        "scale",
        "heads",
        "queries",
        "shard",
        "k",
        "knn_temp",
        "views",
        "beta",
        "centers",
        "mix_alpha",
        "lora_alpha",
        "lora_blocks",
        "head_lr",
    ]:
        if not c[key] > 0:
            raise ValueError(key)
    for key in [
        "parent_top",
        "rank",
        "folds",
        "bootstrap",
        "sibling",
        "sibling_margin",
        "supcon",
        "diversity",
        "bottleneck",
        "wf",
        "wc",
    ]:
        if c[key] < 0:
            raise ValueError(key)
    for key in ["ema", "dropout", "lora_drop"]:
        if not 0 <= c[key] < 1:
            raise ValueError(key)
    if (
        not 0 < c["alpha"] < 1
        or not 0 <= c["angle"] < 1.57
        or not 0 <= c["trigger_distance"] <= 2
    ):
        raise ValueError("range")
    if any(isinstance(v, float) and not math.isfinite(v) for v in c.values()):
        raise ValueError("finite")
    if set(c["ood"]) - set(
        ["nearest", "kth", "mean_distance", "prototype", "predicted", "proto_margin"]
    ) or any(not 0 <= v <= 2 for v in c["ood"].values()):
        raise ValueError("ood")
    if (
        set(c["triggers"])
        - set(["confidence", "margin", "entropy", "hierarchy", "conflict", "distance"])
        or set(c["tta_views"]) - set(["zoom", "local", "letterbox", "flip", "high"])
        or len(set(c["tta_views"])) != len(c["tta_views"])
    ):
        raise ValueError("tta")
    if c["tta"] != "single_view" and not c["tta_views"]:
        raise ValueError("tta_views")
    if "high" in c["tta_views"] and c["size"] == 518:
        raise ValueError("cascade")
    if c["flip"] or c["tta_flip"] or c["mixup"] or c["legacy_floor"]:
        raise ValueError("use flip_ids, mix")
    if any(type(i) != int or i < 0 for i in c["flip_ids"]):
        raise ValueError("flip_ids")
    if c["rank"] and (c["cache"] or c["unfreeze"] or c["progressive"]):
        raise ValueError("LoRA")
    if c["sibling"] and c["fine_head"] == "linear":
        raise ValueError("sibling requires cosine")
    if c["supcon"] and not (
        c["bottleneck"]
        or c["projection"]
        or c["pool"] in ("multi", "attention")
        or c["rank"]
        or c["unfreeze"]
    ):
        raise ValueError("trainable projection required")
    if c["diversity"] and c["pool"] != "multi" or c["bottleneck"] and c["projection"]:
        raise ValueError("projection/pool")
    if c["mix"] != "none" and (
        c["hard"] or c["sibling"] or c["fine_head"] == "arc" or c["supcon"]
    ):
        raise ValueError("hard label loss")
    if (
        c["mix"] == "manifold"
        and (not c["cache"] or c["pool"] in ("multi", "attention"))
        or c["mix"] in ("image", "cutmix")
        and (c["cache"] or c["aspect"] == "letterbox")
    ):
        raise ValueError("mix inputs")
    if c["oof_run"] is not None and (
        not isinstance(c["oof_run"], str) or not c["hard"] or c["domain"] or c["folds"]
    ):
        raise ValueError("oof_run needs hard + source-only training")
    if c["hard"] and c["balanced"]:
        raise ValueError("sampling")
    if not c["cache"] and (c["views"] > 1 or c["half"] or c["migrate"]):
        raise ValueError("cache")
    if c["migrate"] and (
        c["aspect"] != "resize"
        or c["views"] != 1
        or c["size"] != 518
        or c["pool"] == "multi"
    ):
        raise ValueError("migration")
    if not 0 <= c["proto_weight"] <= 1:
        raise ValueError("proto_weight")
    if c["migrate"] is not None and not isinstance(c["migrate"], str):
        raise ValueError("migrate")
    if c["heads"] < 1 or 384 % c["heads"]:
        raise ValueError("heads")
    if c["folds"] and c["cal_split"] != "val":
        raise ValueError("choose OOF or calibration split")
    if c["folds"]:
        from .inference import needs_bank

        if (
            c["folds"] < 2
            or needs_bank(c)
            or c["tta"] != "single_view"
            or c["pool"] not in ("mean", "cls")
            or not c["cache"]
            or c["domain"]
            or c["views"] != 1
            or c.get("init_run")
            or c["ema"]
            or c["balanced"]
            or c["hard"]
        ):
            raise ValueError("crossfit")
    if c["domain"] and (not c["cache"] or c["cal_split"] == "val"):
        raise ValueError("target calibration required")
    c["dynamic"] = c["size"] != 518
    c["spec"]["size"] = [c["size"]] * 2
