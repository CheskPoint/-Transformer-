from PIL import Image, ImageOps, UnidentifiedImageError
from io import BytesIO
from fastapi import HTTPException
LIMIT = 12 * 1024**2


def decode(raw):
    if not 0 < len(raw) <= LIMIT:
        raise HTTPException(413, "图片大小须在 12 MiB 以内")
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
            if (
                max(im.size) > 8192
                or im.width * im.height > 16000000
                or getattr(im, "is_animated", False)
            ):
                raise HTTPException(413, "请使用 1600 万像素以内的单帧图片")
            fmt = im.format
            im.verify()
        with Image.open(BytesIO(raw), formats=[fmt]) as im:
            return ImageOps.exif_transpose(im).convert("RGB"), fmt
    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        UnidentifiedImageError,
    ) as e:
        raise HTTPException(422, "无法解码，请使用完整 JPEG、PNG 或 WebP 图片") from e



