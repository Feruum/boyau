"""Install verified model files. Run after installing boyau.

python scripts/download_models.py            ONNX mask models
python scripts/download_models.py --tracker  also the SAM 2.1 tracker weights (1.2 GB)
"""

import sys
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from boyau import tracker
from boyau.models import FINAL, GENERAL, HUMAN, model_path

BASE = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
FILES = {
    GENERAL: (
        "isnet-general-use.onnx",
        "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
    ),
    HUMAN: (
        "u2net_human_seg.onnx",
        "01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c",
    ),
    FINAL: (
        "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
    ),
}


SAM = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
# name: (checksum, size in bytes); official checkpoints of facebookresearch/sam2
TRACKERS = {
    "sam2.1-hiera-large": (
        "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318",
        898083611,
    ),
    "sam2.1-hiera-base-plus": (
        "a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5",
        323606802,
    ),
}


def verify(path, checksum):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {path}")


def fetch(path, url, checksum, limit):
    if path.exists():
        verify(path, checksum)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as stream:
        with urlopen(url, timeout=90) as response:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
                if stream.tell() > limit:
                    raise ValueError("Unexpected model size")
        stream.close()
        tmp = Path(stream.name)
        verify(tmp, checksum)
        tmp.replace(path)


def install(name):
    asset, checksum = FILES[name]
    fetch(model_path(name), BASE + asset, checksum, 300_000_000)


if __name__ == "__main__":
    for model in FILES:
        install(model)
        print("Verified", model)
    if "--tracker" in sys.argv[1:]:
        for model, (checksum, size) in TRACKERS.items():
            url = f"{SAM}{model.replace('-', '_')}.pt"
            fetch(tracker.weights(model), url, checksum, size)
            print("Verified", model)
