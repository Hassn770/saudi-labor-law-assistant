"""Download the semantic-search model files. Standard library only, so it can run as a build step
before any package is installed:

    python -m app.model_files
"""
import os
import urllib.request
from pathlib import Path

REPO = "Xenova/multilingual-e5-small"
REVISION = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"  # pinned so every machine gets the same file
FILES = ["onnx/model_fp16.onnx", "tokenizer.json"]
LOCAL_DIR = Path(__file__).resolve().parent.parent / "models" / "multilingual-e5-small"
TMP_DIR = Path("/tmp/models/multilingual-e5-small")  # Vercel's only writable folder


def is_complete(d: Path) -> bool:
    return all((d / f).exists() and (d / f).stat().st_size > 0 for f in FILES)


def download(target: Path = LOCAL_DIR) -> Path:
    for name in FILES:
        dest = target / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        urllib.request.urlretrieve(url, part)
        part.replace(dest)
    return target


def model_dir() -> Path:
    """Folder holding the model: bundled copy, else /tmp copy, else download now."""
    for d in (LOCAL_DIR, TMP_DIR):
        if is_complete(d):
            return d
    return download(TMP_DIR if os.getenv("VERCEL") else LOCAL_DIR)


if __name__ == "__main__":
    d = download()
    sizes = {f: round((d / f).stat().st_size / 1e6, 1) for f in FILES}
    print("model ready in", d, sizes)
