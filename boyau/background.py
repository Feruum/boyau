"""A private, normalised photo and one cover crop per export canvas."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, PngImagePlugin

from . import paint
from .media import EngineError
from .settings import Settings
from .storage import atomic, digest, key

LIMIT = 12 * 1024**2


def check_size(w, h):
    if not 0 < w * h <= 40_000_000:
        raise ValueError("background")


def normalize(path):
    try:
        if path.stat().st_size > LIMIT:
            raise ValueError("background")
        # Pillow creates the WebP animation canvas in open(), before load().
        with path.open("rb") as f:
            header = f.read(30)
        if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
            kind = header[12:16]
            if len(header) < 30:
                raise ValueError("background")
            if kind == b"VP8X":
                check_size(
                    *(1 + int.from_bytes(header[i : i + 3], "little") for i in (24, 27))
                )
            elif kind == b"VP8L":
                bits = int.from_bytes(header[21:25], "little")
                check_size(1 + (bits & 16383), 1 + ((bits >> 14) & 16383))
            elif kind == b"VP8 ":
                check_size(
                    *(
                        int.from_bytes(header[i : i + 2], "little") & 16383
                        for i in (26, 28)
                    )
                )
            else:
                raise ValueError("background")
        with Image.open(path, formats=("JPEG", "PNG", "WEBP")) as photo:
            if photo.format not in ("JPEG", "PNG", "WEBP"):
                raise ValueError("background")
            check_size(*photo.size)
            ImageOps.exif_transpose(photo, in_place=True)
            photo.thumbnail((1920, 1920), Image.Resampling.LANCZOS)
            rgb = photo.convert("RGB")
            rgb.info.clear()
            data = BytesIO()
            rgb.save(data, "JPEG", quality=92)
            return data.getvalue()
    except Exception as exc:
        raise EngineError("background", "Invalid background photo.") from exc


def signature(root, cfg):
    if cfg.background != "photo":
        return cfg.background
    source = root / "background.jpg"
    if not source.is_file():
        raise EngineError("background", "Upload a background photo first.")
    brush = [cfg.brush, cfg.dab] if cfg.background_paint else None
    return key(["photo-v1", digest(source), brush])


def backdrop(root, cfg, size, sig, scale=1):
    if cfg.background != "photo":
        return Image.new("RGB", size, cfg.background)
    dab = max(1, min(32, round(cfg.dab * scale)))
    if cfg.aspect:
        sig = key([sig, size, dab])
    cache = root / "backdrop.png"
    if cache.exists():
        with Image.open(cache) as previous:
            if previous.size == size and previous.info.get("signature") == sig:
                return previous.copy()
    with Image.open(root / "background.jpg", formats=("JPEG",)) as photo:
        picture = ImageOps.fit(photo, size, Image.Resampling.LANCZOS)
    if cfg.background_paint:
        bgr = cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2BGR)
        mask = np.full(bgr.shape[:2], 255, np.uint8)
        brush = Settings(brush=cfg.brush, dab=dab)
        painted = paint.paint(bgr, mask, brush, None)
        blurred = cv2.GaussianBlur(painted, (0, 0), max(0.8, max(size) / 800))
        picture = Image.fromarray(cv2.cvtColor(blurred, cv2.COLOR_BGRA2RGB))
    info = PngImagePlugin.PngInfo()
    info.add_text("signature", sig)
    data = BytesIO()
    picture.save(data, "PNG", pnginfo=info, compress_level=2)
    atomic(cache, data.getvalue())
    return picture


def cast(picture, alpha, shadow, offset=None):
    box = alpha.getbbox()
    if box and (offset or box[3] < alpha.height):
        offset = offset or (0, 0)
        # Only the lowest part of the silhouette casts a soft, short shadow.
        x, y, right, bottom = box
        depth = max(2, (bottom - y) // 10)
        band = alpha.crop((x, bottom - depth, right, bottom))
        strip = band.resize((right - x, max(1, depth // 3)))
        pad = depth
        mask = np.pad(np.asarray(strip), pad)
        mask = cv2.GaussianBlur(mask, (0, 0), depth / 3, sigmaY=depth / 10)
        shade = Image.fromarray(np.uint8(mask * (0.55 * shadow)))
        picture.paste(
            0,
            (offset[0] + x - pad, offset[1] + bottom - pad - strip.height // 2),
            shade,
        )


def composite(base, frame, shadow, layers=None, framing=None):
    picture = base.copy()
    origin = (0, 0)
    if framing:
        box, dims, origin, scale = framing
        frame = frame.crop(box).resize(dims, Image.Resampling.LANCZOS)
    alpha = frame.getchannel("A")
    if shadow and layers is not None:
        for sprite, pos in layers:
            mask = sprite.getchannel("A")
            if framing:
                pos = tuple(
                    o + round((p - b) * scale) for o, p, b in zip(origin, pos, box)
                )
                mask = mask.resize(
                    tuple(max(1, round(d * scale)) for d in mask.size),
                    Image.Resampling.LANCZOS,
                )
            cast(picture, mask, shadow, pos)
    elif shadow:
        cast(picture, alpha, shadow, origin if framing else None)
    picture.paste(frame, origin, mask=alpha)
    return picture
