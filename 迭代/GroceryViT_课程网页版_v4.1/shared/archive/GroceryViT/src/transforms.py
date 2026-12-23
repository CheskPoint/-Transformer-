from dataclasses import asdict, dataclass

from PIL import ImageOps
from torchvision.transforms import InterpolationMode, v2


@dataclass(frozen=True)
class PreprocessSpec:
    size: tuple[int, int] = (224, 224)
    mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    std: tuple[float, ...] = (0.229, 0.224, 0.225)
    resize: str = "direct_bilinear_antialias"
    color: str = "exif_transpose_rgb"
    scaling: str = "uint8_div_255"

    def as_dict(self) -> dict:
        return asdict(self)


def build_transform(spec: PreprocessSpec):
    if (spec.resize, spec.color, spec.scaling) != (
        "direct_bilinear_antialias", "exif_transpose_rgb", "uint8_div_255"
    ):
        raise ValueError("Unsupported preprocessing spec")
    import torch

    resize_and_normalize = v2.Compose([
        v2.Resize(spec.size, interpolation=InterpolationMode.BILINEAR, antialias=True),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(spec.mean, spec.std),
    ])

    # A top-level callable with a composed transform is picklable by Windows workers.
    return RGBTransform(resize_and_normalize)


@dataclass(frozen=True)
class RGBTransform:
    transform: object

    def __call__(self, image):
        return self.transform(ImageOps.exif_transpose(image).convert("RGB"))
