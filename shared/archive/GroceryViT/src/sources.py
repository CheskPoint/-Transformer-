from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

from .io_utils import atomic_write, sha256_file


DATASET_COMMIT = "fc80ba90f803d79d0383df52c5a4ac5de99ff6fc"
DATASET_REPO = "https://github.com/marcusklasson/GroceryStoreDataset"
DATASET_ARCHIVE_URL = f"https://codeload.github.com/marcusklasson/GroceryStoreDataset/zip/{DATASET_COMMIT}"
DEIT_REPO = "timm/deit_tiny_patch16_224.fb_in1k"
DEIT_REVISION = "80e968688553f219e4a86f940ed945a23709c16f"


@dataclass(frozen=True)
class PublishedWeight:
    filename: str
    url: str
    sha256: str


WEIGHTS = {
    "resnet18": PublishedWeight(
        "resnet18-f37072fd.pth",
        "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    ),
    "deit_tiny": PublishedWeight(
        "deit-tiny-fb-in1k.safetensors",
        f"https://huggingface.co/{DEIT_REPO}/resolve/{DEIT_REVISION}/model.safetensors",
        "21d4764d94f6c3ffdb6da3581115a0a1ee2d505537d96883b540e54766407c9e",
    ),
}


def fetch(url: str, destination: Path, validate) -> None:
    def download(handle):
        # curl inherits the workstation's HTTPS proxy and TLS settings.
        request = subprocess.run(
            ["curl.exe" if shutil.which("curl.exe") else "curl", "--fail", "--silent", "--show-error",
             "--location", "--retry", "2", "--connect-timeout", "12", "--max-time", "180", url],
            stdout=handle,
            check=False,
        )
        if request.returncode:
            raise RuntimeError(f"curl exit {request.returncode}: {url}")
        handle.flush()
        validate(Path(handle.name))

    atomic_write(destination, download)


def require_weight(directory: Path, name: str, *, download: bool = False) -> tuple[Path, str]:
    source = WEIGHTS[name]
    path = directory / source.filename

    def validate(candidate: Path) -> str:
        digest = sha256_file(candidate)
        if digest != source.sha256:
            raise ValueError(f"Unexpected SHA-256 for {name}: {digest}")
        return digest

    if not path.exists() and download:
        fetch(source.url, path, validate)
    return path, validate(path)


def zip_commit(path: Path) -> str:
    with ZipFile(path) as archive:
        return archive.comment.decode("ascii")
