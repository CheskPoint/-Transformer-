"""Build the standalone course ZIP from a checkout of the final GitHub project."""
from pathlib import Path
import json
import zipfile
import sys

root = Path(__file__).resolve().parent
course = root / "course"
sys.path.insert(0, str(course))
from freeze import verify

def main():
    verify(course)
    paths = set(json.loads((course / "snapshot.json").read_text(encoding="utf8")))
    paths.update(("course/snapshot.json", "README.md", ".gitattributes"))
    for name in ("audit.md", "selection.md", "attention.log", "parity.log",
                 "site_test2.log", "check3.log", "cli.log"):
        paths.add("course/" + name)
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "GroceryViT_Course.zip"
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name in sorted(paths):
            archive.write(root / name, name)
    print(output.resolve())

if __name__ == "__main__":
    main()
