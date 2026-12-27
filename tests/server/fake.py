"""Use real validation and tiny deterministic frames instead of model inference."""

import io
import json
import os
import time

from PIL import Image, ImageDraw

from boyau.media import Cancelled, EngineError, probe
from boyau.settings import Settings

__all__ = ["Cancelled", "Engine", "EngineError", "Settings"]
# The order the real engine registers them in.
EXPORTS = (
    ("frames.zip", "zip"),
    ("desktop-0.webp", "atlas"),
    ("desktop.json", "json"),
    ("mobile-0.webp", "atlas"),
    ("mobile.json", "json"),
    ("animation.webm", "webm"),
    ("preview.webp", "preview"),
    ("demo.html", "html"),
)


def preview(folder, settings, subjects, frame):
    time.sleep(float(os.getenv("FAKE_PREVIEW_DELAY", "0")))
    if os.getenv("FAKE_PREVIEW_FAIL"):
        raise EngineError("preview", "secret " + str(folder))
    masks = [folder / f"masks/draft/{s}/{frame:05}.png" for s in subjects]
    picture = Image.new("RGBA", (160, 90), "#673110")
    picture.putalpha(Image.open(masks[0]))
    data = io.BytesIO()
    picture.save(data, "WEBP")
    return data.getvalue()


class Engine:
    def __init__(self, folder, settings, progress, cancelled):
        self.folder, self.settings = folder, settings
        self.progress, self.cancelled = progress, cancelled

    def probe(self, video):
        if video.read_bytes() == b"overrun":
            (self.folder / "partial.tmp").write_bytes(bytes(2_000_000))
            time.sleep(20)
        if video.read_bytes() == b"slow":
            time.sleep(20)
        if video.read_bytes() == b"crash":
            os._exit(5)
        if video.read_bytes() == b"valid":
            return {
                "width": 160,
                "height": 90,
                "fps": 10,
                "duration": 8,
                "codec": "h264",
                "has_alpha": False,
            }
        return probe(video)

    def save(self, state):
        (self.folder / "state.json").write_text(json.dumps(state))
        return state

    def set_points(self, points):
        self.save(dict(self.state(), points=points))

    def draft(self, video):
        for i in range(5):
            self.progress("extract", i, 5)
            for sub in ["frames", "masks/draft/1"]:
                (self.folder / sub).mkdir(exist_ok=True, parents=True)
            Image.new("RGB", (160, 90), "#769993").save(
                self.folder / f"frames/{i:05}.jpg"
            )
            mask = Image.new("L", (160, 90))
            ImageDraw.Draw(mask).ellipse((40 + i * 5, 10, 110 + i * 5, 80), 255)
            mask.save(self.folder / f"masks/draft/1/{i:05}.png")
        return self.save(
            {
                "frames": {"count": 5, "width": 160, "height": 90, "fps": 10},
                "subjects": [
                    {
                        "id": 1,
                        "color": "#ff2244",
                        "bbox": [40, 10, 110, 80],
                        "coverage": 1,
                    }
                ],
                "checks": [],
                "loops": [],
                "exports": [],
                **json.loads(os.getenv("FAKE_DRAFT", "{}")),
                "stage": "subjects",
            }
        )

    def edit_mask(self, subject, frame, png):
        path = self.folder / "masks/edited/1"
        path.mkdir(parents=True, exist_ok=True)
        Image.open(png).save(path / f"{frame:05}.png")

    def state(self):
        return json.loads((self.folder / "state.json").read_text())

    def finish(self, subjects):
        # FAKE_PACE (seconds per frame) makes progress visible to a browser.
        pace = float(os.getenv("FAKE_PACE", "0"))
        state = self.save(dict(self.state(), device="cuda"))
        for i in range(5):
            self.progress("final", i, 5)
            time.sleep(pace)
        tracker = os.getenv("FAKE_TRACKER", "sam2")
        self.save(
            dict(
                state,
                tracker=tracker,
                points_applied=tracker != "none",
                timing={"final": 5 * pace or 0.1},
            )
        )
        return self.repaint()

    def repaint(self):
        time.sleep(float(os.getenv("FAKE_REPAINT_DELAY", "0")))
        state = self.state()
        folder = self.folder / "painted/1"
        folder.mkdir(exist_ok=True, parents=True)
        for i in range(5):
            image = Image.new("RGB", (160, 90), "#673110")
            edited = self.folder / f"masks/edited/1/{i:05}.png"
            image.putalpha(
                Image.open(
                    edited
                    if edited.exists()
                    else self.folder / f"masks/draft/1/{i:05}.png"
                )
            )
            image.save(folder / f"{i:05}.png")
        (self.folder / "export").mkdir(exist_ok=True)
        exports = []
        for name, kind in EXPORTS + (
            (("video.mp4", "mp4"),) if self.settings.background else ()
        ):
            data = b"<html></html>"
            if name == "desktop.json":
                data = json.dumps(
                    {"width": 160, "height": 90, "frames": [], "sprites": []}
                ).encode()
            (self.folder / "export" / name).write_bytes(data)
            exports.append(
                {
                    "path": "export/" + name,
                    "name": name,
                    "kind": kind,
                    "bytes": len(data),
                }
            )
        return self.save(
            dict(
                state,
                stage="export",
                checks=[
                    {"frame": i, "subject": 1, "flagged": True, "reasons": [reason]}
                    for i, reason in enumerate(
                        [
                            "part_lost",
                            "background_between",
                            "collapse",
                            "cut_by_frame",
                        ],
                        1,
                    )
                ],
                loops=[{"start": 0, "end": 4, "score": 0.9}],
                loop_choice=0,
                exports=exports,
            )
        )
