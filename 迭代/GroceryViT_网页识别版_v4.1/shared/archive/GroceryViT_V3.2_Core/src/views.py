import torch
from PIL import Image, ImageOps
from torchvision import transforms as T
from torchvision.transforms import functional as V

from .data import Images, transform


class Views(Images):
    def __init__(self, rows, cfg, train=False):
        super().__init__(rows, None)
        self.cfg, self.train = cfg, train

    def __getitem__(self, i):
        path, y, z = self.rows[i]
        return self.view(i, 0), y, z, path

    def view(self, i, v):
        path, y, _ = self.rows[i]
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        cfg = self.cfg
        if v:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(cfg["seed"] + i * 1009 + v)
                return prepare(im, cfg, y, True, v)
        return prepare(im, cfg, y, self.train and cfg["augment"] != "none")


def prepare(im, cfg, label=-1, augment=False, view=0):
    spec = cfg["spec"]
    size = spec["size"][0]
    interp = T.InterpolationMode(spec["interpolation"])
    safe = label in cfg["flip_ids"]
    if augment:
        if not view or view % 3 in (0, 1):
            im = T.ColorJitter(0.12, 0.12)(im)
        if safe and (not view or view % 3 == 0):
            im = T.RandomHorizontalFlip()(im)
        if view and view % 3 == 2 or cfg["crop"]:
            im = T.RandomResizedCrop(
                im.size[::-1],
                scale=(0.88, 1.0),
                ratio=(0.96 * im.width / im.height, 1.04 * im.width / im.height),
                interpolation=interp,
            )(im)
        if not view:
            im = T.RandomAffine(
                5,
                translate=(0.03, 0.03),
                scale=(0.96, 1.04),
                interpolation=T.InterpolationMode.BILINEAR,
            )(im)
            im = T.RandomApply([T.GaussianBlur(3, (0.1, 0.8))], p=0.12)(im)
    if cfg["aspect"] == "letterbox":
        im = V.resize(
            im, [max(1, round(a * size / max(im.size))) for a in im.size[::-1]], interp
        )
        h, w = im.height, im.width
        i, j = (size - h) // 2, (size - w) // 2
        x = torch.zeros(4, size, size)
        x[:3, i : i + h, j : j + w] = V.normalize(
            V.to_tensor(im), spec["mean"], spec["std"]
        )
        x[3, i : i + h, j : j + w] = 1
    else:
        if cfg["aspect"] == "center":
            im = V.center_crop(V.resize(im, size, interp), size)
        x = transform(spec=spec)(im)
    if augment and not view:
        x[:3] = T.RandomErasing(p=0.15, scale=(0.01, 0.04))(x[:3])
    return x


def extra_views(path, cfg, pred):
    with Image.open(path) as image:
        im = ImageOps.exif_transpose(image).convert("RGB")
    for view in cfg["tta_views"]:
        if view == "flip" and pred in cfg["flip_ids"]:
            yield prepare(ImageOps.mirror(im), cfg)
        if view == "letterbox" and cfg["aspect"] != "letterbox":
            yield prepare(im, dict(cfg, aspect="letterbox"))
        if view == "zoom":
            yield prepare(
                V.center_crop(im, [round(a / 1.2) for a in im.size[::-1]]), cfg
            )
        if view == "local":
            yield prepare(
                im.crop(
                    (
                        0,
                        0,
                        max(1, round(0.9 * im.width)),
                        max(1, round(0.9 * im.height)),
                    )
                ),
                cfg,
            )
        if view == "high":
            yield prepare(im, dict(cfg, spec=dict(cfg["spec"], size=[518, 518])))
