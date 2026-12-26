import hashlib, json, threading, time
from pathlib import Path
from io import BytesIO
from functools import lru_cache
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from fastapi import HTTPException
from src.io_utils import sha256_file

BASE = Path(__file__).resolve().parents[1]
LOCK = BASE / "configs/p5.lock.json"
LABEL = BASE / "results/audit/official-v2/labels.json"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


if (
    sha256_file(LOCK)
    != "c6bbef6c839ce5ee53313dd6b5a8969356a7a9470c7f58621b6a2b969154e7cf"
):
    raise RuntimeError("P5 配置摘要不一致")
plan = read(LOCK)
runs = {f"{r['model']}_{r['seed']}": r for r in plan["runs"]}
default = plan["primary"] + "_43"
if sha256_file(LABEL) != runs[default]["labels_sha256"]:
    raise RuntimeError("标签摘要不一致")
labels = read(LABEL)
parent = np.array(plan["parent"])
mutex = threading.Lock()
status = {}
device = "cpu"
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


@lru_cache(maxsize=2)
def load(name):
    global device
    import torch
    from src.models import GroceryClassifier

    torch.set_num_threads(8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    r = runs[name]
    path = BASE / r["directory"] / "weights.pt"
    try:
        if sha256_file(path) != r["weights.pt_sha256"]:
            raise ValueError("hash mismatch")
        net = GroceryClassifier(
            r["model"], labels, Path("."), r["seed"], _from_checkpoint=True
        )
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if json.loads(json.dumps(net.preprocess.as_dict())) != plan["preprocess"]:
            raise ValueError("preprocessing mismatch")
        net.eval().to(device)
        status[name] = "已校验"
        return net
    except Exception as e:
        status[name] = "权重不可用"
        raise HTTPException(503, "模型加载失败，请检查权重文件及摘要") from e


def infer(raw, name, rotation, crop):
    if name not in runs:
        raise HTTPException(404, "未注册的模型")
    if not mutex.acquire(False):
        raise HTTPException(429, "模型正在处理另一张图片，请稍后重试")
    try:
        import torch
        from src.transforms import build_transform
        from src.selective import probabilities, predict, decide

        net = load(name)
        r = runs[name]
        start = time.perf_counter()
        im, _ = decode(raw)
        if rotation:
            im = im.rotate(-rotation, expand=True)
        if crop:
            x, y, w, h = crop
            if min(x, y) < 0 or min(w, h) < 1 or x + w > im.width or y + h > im.height:
                raise HTTPException(422, "裁剪范围超出图片")
            im = im.crop((x, y, x + w, y + h))
        with torch.inference_mode():
            x = build_transform(net.preprocess)(im)[None].to(device)
            t = time.perf_counter()
            out = net(x)
            z = (
                torch.cat(
                    [v for v in (out.fine_logits, out.coarse_logits) if v is not None],
                    1,
                )
                .cpu()
                .numpy()
                .astype(float)
            )
            ms = (time.perf_counter() - t) * 1000
        p0 = probabilities(z, parent)
        p = probabilities(z, parent, *r["temperature"])
        f, c, pf, pc, same = predict(p, parent)
        ch = r["choices"]["S4"]
        d = int(decide("S4", pf, pc, same, ch["tf"], ch["tc"])[0])

        def candidate(level, i):
            return dict(
                id=int(i),
                logit=float(z[0, i + 81 * level])
                if level == 0 or z.shape[1] > 81
                else None,
                softmax=float(p0[level][0, i]),
                score=float(p[level][0, i]),
            )

        return dict(
            model=name,
            version="p4-v1 / p5 S4",
            weight=r["weights.pt_sha256"],
            mapping=r["labels_sha256"],
            preprocess=plan["preprocess"],
            temperature=r["temperature"],
            threshold=ch,
            device=device,
            rotation=rotation,
            crop=crop,
            sha=hashlib.sha256(raw).hexdigest(),
            route=["reject", "coarse", "fine"][d],
            fine=candidate(0, f[0]),
            coarse=candidate(1, c[0]),
            consistent=bool(same[0]),
            candidates=[candidate(0, i) for i in np.argsort(-p[0][0])[:5]],
            ms=ms,
            total_ms=(time.perf_counter() - start) * 1000,
        )
    finally:
        mutex.release()
