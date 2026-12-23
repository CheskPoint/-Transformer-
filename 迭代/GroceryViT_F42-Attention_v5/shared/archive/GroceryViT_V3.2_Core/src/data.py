import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

COLS = (
    "Class ID (int)",
    "Class Name (str)",
    "Coarse Class ID (int)",
    "Coarse Class Name (str)",
)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def locate(root):
    root = Path(root).resolve()
    for p in (
        root,
        root / "dataset",
        root / "GroceryStoreDataset-master" / "dataset",
        root / "GroceryStoreDataset" / "dataset",
    ):
        if all(
            (p / n).is_file()
            for n in ("classes.csv", "train.txt", "val.txt", "test.txt")
        ):
            return p
    raise FileNotFoundError("找不到官方 dataset 目录及四个标签文件: " + str(root))


def read_data(root, extra=None, audit=False):
    root = locate(root)
    with (root / "classes.csv").open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    fs = {}
    cs = {}
    relation = {}
    for r in raw:
        fi, fn, ci, cn = [r[k] for k in COLS]
        fi, ci = int(fi), int(ci)
        if fi in fs or (ci in cs and cs[ci] != cn):
            raise ValueError("类别映射冲突")
        fs[fi] = fn
        cs[ci] = cn
        relation[fi] = ci
    fids = sorted(fs)
    cids = sorted(cs)
    fm = {v: i for i, v in enumerate(fids)}
    cm = {v: i for i, v in enumerate(cids)}
    meta = {
        "fine_ids": fids,
        "coarse_ids": cids,
        "fine_names": [fs[i] for i in fids],
        "coarse_names": [cs[i] for i in cids],
        "parents": [cm[relation[i]] for i in fids],
    }
    rows = {
        k: []
        for k in (
            "train",
            "val",
            "test",
            "extra_train",
            "extra_val",
            "extra_test",
            "calibration",
            "unknown_val",
            "unknown_test",
        )
    }
    groups = {}
    seen = {}
    digests = {}

    def add(path, fi, ci, split, group_keys=None):
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if not split.startswith("unknown_") and relation[fi] != ci:
            raise ValueError(f"父类错误: {path}")
        if path in seen:
            raise ValueError(f"重复路径: {path}")
        seen[path] = split
        for group in group_keys or ():
            if group in groups and groups[group] != split:
                raise ValueError(f"实拍组跨集合: {group}")
            groups[group] = split
        if audit:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                im.convert("RGB").load()
            h = sha(path)
            if h in digests and digests[h] != split:
                raise ValueError(f"跨集合相同文件: {path}")
            digests[h] = split
        rows[split].append(
            (
                str(path),
                fm[fi] if fi is not None else -1,
                cm[ci] if ci is not None else -1,
            )
        )

    for split in ("train", "val", "test"):
        with (root / (split + ".txt")).open(encoding="utf-8-sig", newline="") as f:
            for line in csv.reader(f, skipinitialspace=True):
                if not line:
                    continue
                rel, fi, ci = [v.strip() for v in line]
                p = (root / rel).resolve()
                if not p.is_relative_to(root):
                    raise ValueError("路径越界")
                add(p, int(fi), int(ci), split)
    if extra:
        extra = Path(extra).resolve()
        with extra.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                split = r["split"].strip()
                if split in ("train", "val", "test"):
                    split = "extra_" + split
                if split not in (
                    "extra_train",
                    "extra_val",
                    "extra_test",
                    "calibration",
                    "unknown_val",
                    "unknown_test",
                ):
                    raise ValueError("实拍划分错误")
                source, entity, batch = [
                    (r.get(k) or "").strip() for k in ("source", "entity", "batch")
                ]
                if not all((source, entity, batch)):
                    raise ValueError("缺少来源、实体或批次")
                if split.startswith("unknown_"):
                    if r["fine_id"].strip() or not r.get("true_label", "").strip():
                        raise ValueError("未知类需填写真实名称，留空 fine_id")
                    fi = ci = None
                else:
                    fi = int(r["fine_id"])
                    ci = relation[fi]
                add(
                    extra.parent / r["path"],
                    fi,
                    ci,
                    split,
                    [("entity", entity), ("batch", batch)],
                )
    if {x[1] for x in rows["train"]} != set(range(len(fids))):
        raise ValueError("训练集缺类")
    return meta, rows


def preprocessing(arch):
    import timm

    from .model import MODELS

    cfg = timm.get_pretrained_cfg(MODELS.get(arch, MODELS["deit"]))
    return {
        "size": list(cfg.input_size[-2:]),
        "mean": list(cfg.mean),
        "std": list(cfg.std),
        "interpolation": cfg.interpolation,
    }


def transform(train=False, augment=True, spec=None, flip=None):
    spec = spec or preprocessing("deit")
    # 统一尺寸；轻微几何和亮度扰动，不做强色相变换
    ops = [
        T.Resize(spec["size"], interpolation=InterpolationMode(spec["interpolation"]))
    ]
    if train and augment and augment != "none":
        ops += [
            T.RandomApply(
                [
                    T.RandomAffine(
                        8,
                        translate=(0.05, 0.05),
                        scale=(0.92, 1.08),
                        interpolation=InterpolationMode.BILINEAR,
                    )
                ],
                p=0.6,
            ),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.08),
            T.RandomApply([T.GaussianBlur(5, (0.1, 1.1))], p=0.15),
        ]
        if augment == "moderate":
            ops[1] = T.RandomApply(
                [
                    T.RandomAffine(
                        6,
                        translate=(0.04, 0.04),
                        scale=(0.95, 1.05),
                        interpolation=InterpolationMode.BILINEAR,
                    )
                ],
                p=0.6,
            )
            ops[3] = T.ColorJitter(brightness=0.12, contrast=0.12)
        if flip is False or (flip is None and augment == "moderate"):
            ops.pop(2)
    ops += [T.ToTensor(), T.Normalize(spec["mean"], spec["std"])]
    if train and augment == "moderate":
        ops.append(T.RandomErasing(p=0.15, scale=(0.01, 0.045)))
    return T.Compose(ops)


class Images(Dataset):
    def __init__(self, rows, tf):
        self.rows = rows
        self.tf = tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p, f, c = self.rows[i]
        with Image.open(p) as im:
            x = self.tf(ImageOps.exif_transpose(im).convert("RGB"))
        return x, f, c, p


def dump(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )
