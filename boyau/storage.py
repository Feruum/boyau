import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from .media import EngineError


def load(path, default=None):
    if path.exists():
        return json.loads(path.read_bytes())
    return default


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as f:
        f.write(data)
        f.close()
        os.replace(f.name, path)


def save(path, value):
    atomic(path, json.dumps(value, ensure_ascii=False, allow_nan=False).encode())


def write(path, image):
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok:
        raise EngineError("write", "Image encoding failed.")
    atomic(path, buf)


def read(path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise EngineError("missing", "Missing or corrupt frame.")
    return im


def file(root, stage, i, subject=None):
    folder = Path(root) / stage
    if subject is not None:
        folder /= str(subject)
    ext = "jpg" if stage in ("frames", "preview") else "png"
    return folder / f"{i:05d}.{ext}"
