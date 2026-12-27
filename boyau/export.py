"""Bounded atlas pages and a shared lossless source for all playback formats."""

import base64
import math
import tempfile
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from . import herd, sound
from .background import backdrop, composite, signature
from .media import EngineError, run
from .settings import ASPECTS
from .storage import file, load, read, save


class Atlas:
    def __init__(self, folder, name, scale, quality):
        self.folder, self.name, self.scale, self.quality = folder, name, scale, quality
        self.entries = []
        self.drawn = {}
        self.pages = []
        self.canvas = None
        self.x = self.y = self.row = self.width = 0

    def flush(self):
        if self.canvas is None:
            return
        name = f"{self.name}-{len(self.pages)}.webp"
        h = self.y + self.row
        if not cv2.imwrite(
            str(self.folder / name),
            self.canvas[:h, : self.width],
            [cv2.IMWRITE_WEBP_QUALITY, self.quality],
        ):
            raise EngineError("export", "Atlas encoding failed.")
        self.pages.append({"name": name, "width": self.width, "height": h})
        self.x = self.y = self.row = self.width = 0
        self.canvas = None

    def add(self, frame, sid, rgba, offset, source=None):
        """source names the drawing: shown again, it is stored once."""
        x, y, w, h = cv2.boundingRect(rgba[:, :, 3])
        if not w:
            return
        entry = {
            "frame": frame,
            "subject": sid,
            "offset": [
                round((x + offset[0]) * self.scale),
                round((y + offset[1]) * self.scale),
            ],
        }
        if source is not None and (source, sid) in self.drawn:
            self.entries.append(entry | self.drawn[source, sid])
            return
        sprite = Image.fromarray(rgba[y : y + h, x : x + w])
        w, h = [max(1, round(v * self.scale)) for v in (w, h)]
        if self.scale != 1:
            sprite = sprite.resize((w, h), Image.Resampling.LANCZOS)
        if self.x + w > 4096:
            self.x = 0
            self.y += self.row + 2
            self.row = 0
        if self.y + h > 4096:
            self.flush()
        if self.canvas is None:
            self.canvas = np.zeros((4096, 4096, 4), np.uint8)
        self.canvas[self.y : self.y + h, self.x : self.x + w] = np.asarray(sprite)
        place = {"page": len(self.pages), "rect": [self.x, self.y, w, h]}
        self.drawn[source, sid] = place
        self.entries.append(entry | place)
        self.width = max(self.width, self.x + w)
        self.row = max(self.row, h)
        self.x += w + 2


def encoder(settings):
    return [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-filter_threads",
        "2",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "image2",
        "-codec_whitelist",
        "png",
        "-threads",
        "2",
        "-framerate",
        str(settings.fps),
        "-i",
        "%05d.png",
        "-an",
        "-threads",
        "2",
    ]


def export(
    root, settings, subjects, sequence, size, notify, cancel, sig=None, reuse=None,
    source=None, warnings=None
):
    # The PNG archive already includes every subject, loop translation and hold.
    if sig is None:
        sig = signature(root, settings)
    first = 0 if reuse else len(sequence) + 2
    total = first + (len(sequence) + 1 if sig else 0)
    items = reuse or transparent(
        root, settings, subjects, sequence, size, lambda i, n: notify(i, total), cancel
    )
    dest = root / "export/video.mp4"
    if not sig:
        dest.unlink(missing_ok=True)
        if reuse:
            notify(1, 1)
        return items
    notify(first, total)
    archive = next(item for item in items if item["kind"] == "zip")
    w, h = archive["width"], archive["height"]
    w, h = w + w % 2, h + h % 2
    framing = None
    if settings.aspect:
        w, h = ASPECTS[settings.aspect]
        framing = herd.framing(load(root / "export/desktop.json"), (w, h))
    base = backdrop(root, settings, (w, h), sig, framing[3] if framing else 1)
    mux = settings.repeat > 1 or settings.sound != "none" or (
        settings.aspect and len(sequence) > 60 * settings.fps
    )
    shadows = None
    if settings.herd > 1 and settings.shadow:
        copies = load(root / "export/desktop.json")["copies"]
        shadows = herd.layers(root, subjects, sequence, size, copies, settings.hold)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        folder = Path(temp)
        with ZipFile(root / archive["path"]) as frames:
            for i in range(len(sequence)):
                name = f"{i:05d}.png"
                with frames.open(name) as src, Image.open(src) as frame:
                    picture = composite(
                        base, frame, settings.shadow, shadows(i) if shadows else None, framing
                    )
                    picture.save(folder / name, compress_level=1)
                notify(first + i + 1, total)
        run(
            encoder(settings)
            + [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                # No reordered timestamps at stream-copy seams or the 60 s cut.
                *(["-bf", "0", "cycle.mp4"] if mux else [dest.name]),
            ],
            folder,
            300,
            cancel,
        )
        if mux:
            shot = load(root / "state.json", {}).get("shot", {})
            start = settings.start + (shot.get("start", 0) + sequence[0][0]) / settings.fps
            forward = len(sequence)
            if settings.mode == "pingpong":
                forward = max(i for i, _, _ in sequence) + 1
                if "end" in shot:
                    forward = shot["end"] - shot["start"]
            missing = sound.mux(
                folder, settings, len(sequence), source or root / "source",
                start, forward / settings.fps, cancel
            )
            if missing and warnings is not None:
                warnings.append("no_audio")
        (folder / dest.name).replace(dest)
    notify(total, total)
    return [
        {
            "name": dest.name,
            "kind": "mp4",
            "path": "export/video.mp4",
            "bytes": dest.stat().st_size,
            "width": w,
            "height": h,
        },
        *items,
    ]


def transparent(root, settings, subjects, sequence, size, notify, cancel):
    with tempfile.TemporaryDirectory(dir=root) as temp:
        folder = Path(temp)
        dest = root / "export"
        dest.mkdir(exist_ok=True)
        items = []

        def register(name, kind, w, h):
            items.append(
                {
                    "name": name,
                    "kind": kind,
                    "path": "export/" + name,
                    "bytes": (folder / name).stat().st_size,
                    "width": w,
                    "height": h,
                }
            )

        atlases = [
            Atlas(folder, "desktop", 1, settings.webp_quality),
            Atlas(folder, "mobile", settings.mobile_scale, settings.webp_quality),
        ]
        px = max(abs(x) for _, x, _ in sequence)
        py = max(abs(y) for _, _, y in sequence)
        w, h = size[0] + 2 * px, size[1] + 2 * py
        total = len(sequence) + 2

        def unit(j, canvas=None):
            i, x, y = sequence[j]
            offset = x + px, y + py
            for sid in subjects:
                bgra = read(file(root, "painted", i, sid))
                for atlas in atlases:
                    atlas.add(j, sid, bgra, offset, i)
                if canvas is not None:
                    canvas.alpha_composite(
                        Image.fromarray(cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)), offset
                    )

        copies = None
        if settings.herd > 1:
            # All translated poses contribute to one stable ground and canvas.
            for j in range(len(sequence)):
                notify(0, total)
                unit(j)
            (w, h), copies = herd.layout(
                settings, atlases[0].entries, (w, h), len(sequence)
            )
            layers = herd.layers(root, subjects, sequence, size, copies, settings.hold)
        with ZipFile(folder / "frames.zip", "w") as archive:
            for j in range(len(sequence)):
                notify(j, total)
                canvas = Image.new("RGBA", (w, h))
                if copies:
                    for sprite, pos in layers(j):
                        canvas.alpha_composite(sprite, pos)
                else:
                    unit(j, canvas)
                path = folder / f"{j:05d}.png"
                canvas.save(path, compress_level=2)
                archive.write(path, path.name)
        register("frames.zip", "zip", w, h)
        for atlas in atlases:
            atlas.flush()
            for page in atlas.pages:
                register(page["name"], "atlas", page["width"], page["height"])
            name = atlas.name + ".json"
            aw, ah = [math.ceil(v * atlas.scale) for v in (w, h)]
            meta = {
                "fps": settings.fps,
                "width": aw,
                "height": ah,
                "scale": atlas.scale,
                "frames": [i for i, _, _ in sequence],
                "pages": atlas.pages,
                "sprites": atlas.entries,
            }
            if copies:
                meta["hold"] = settings.hold
                meta["copies"] = [
                    c | {"offset": [v * atlas.scale for v in c["offset"]]}
                    for c in copies
                ]
            save(folder / name, meta)
            register(name, "json", aw, ah)
        command = encoder(settings)
        notify(total - 2, total)
        run(
            command
            + [
                "-c:v",
                "libvpx-vp9",
                "-pix_fmt",
                "yuva420p",
                "-auto-alt-ref",
                "0",
                "-lag-in-frames",
                "0",
                "-deadline",
                "realtime",
                "-cpu-used",
                "5",
                "-b:v",
                "0",
                "-crf",
                "28",
                "animation.webm",
            ],
            folder,
            300,
            cancel,
        )
        register("animation.webm", "webm", w, h)
        notify(total - 1, total)
        scale = min(1, 480 / max(w, h))
        pw, ph = [max(1, round(v * scale)) for v in (w, h)]
        run(
            command
            + [
                "-vf",
                f"scale={pw}:{ph}:flags=lanczos",
                "-c:v",
                "libwebp_anim",
                "-quality",
                str(settings.webp_quality),
                "-loop",
                "0",
                "preview.webp",
            ],
            folder,
            180,
            cancel,
        )
        register("preview.webp", "preview", pw, ph)
        prefix = b"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Boyau</title>
<style>body{margin:0;background:#ebe4d5;display:grid;place-items:center;min-height:100vh}
video{max-width:100%;max-height:95vh}</style>
<video controls autoplay muted playsinline loop src="data:video/webm;base64,"""
        with (
            (folder / "animation.webm").open("rb") as video,
            (folder / "demo.html").open("wb") as html,
        ):
            html.write(prefix)
            # Whole triples avoid padding characters in the middle of the stream.
            while chunk := video.read(3 * 65536):
                html.write(base64.b64encode(chunk))
            html.write(b'"></video></html>')
        register("demo.html", "html", w, h)
        for item in items:
            (folder / item["name"]).replace(dest / item["name"])
        notify(total, total)
        return items
