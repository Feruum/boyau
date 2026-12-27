"""Inspect a completed job without decoding the source again.

Example: python scripts/contact_sheet.py job --stage painted --step 3 -o look.jpg
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw


def sheet(root, stage, step, width, count, output):
    state = json.loads((root / "state.json").read_bytes())
    frames = state["frames"]
    ids = sorted({c["subject"] for c in state["checks"]}) or [
        t["id"] for t in state["subjects"]
    ]
    indices = list(range(0, frames["count"], step))
    if stage == "loop":
        order = json.loads((root / "export/desktop.json").read_bytes())["frames"]
        indices = list(range(max(0, len(order) - 3), len(order))) + list(
            range(min(3, len(order)))
        )
    cols = min(count, len(indices))
    height = max(1, round(width * frames["height"] / frames["width"]))
    rows = (len(indices) + cols - 1) // cols
    if width * cols * height * rows > 60_000_000:
        raise ValueError("Increase --step or reduce --width")
    contact = Image.new("RGB", (width * cols, height * rows), "#343434")
    for k, i in enumerate(indices):
        size = frames["width"], frames["height"]
        tile = Image.new("RGBA", size, "#98989a")
        if stage == "loop":
            with (
                ZipFile(root / "export/frames.zip") as archive,
                archive.open(f"{i:05d}.png") as stream,
                Image.open(stream) as im,
            ):
                tile = Image.new("RGBA", im.size, "#98989a")
                tile.alpha_composite(im)
        if stage == "frames":
            with Image.open(root / f"frames/{i:05d}.jpg") as im:
                tile.paste(im)
        for sid in ids:
            if stage in ("loop", "frames"):
                break
            if stage == "painted":
                with Image.open(root / f"painted/{sid}/{i:05d}.png") as im:
                    tile.alpha_composite(im)
            else:
                with (
                    Image.open(root / f"frames/{i:05d}.jpg") as im,
                    Image.open(root / f"masks/{stage}/{sid}/{i:05d}.png") as matte,
                ):
                    tile.paste(im, mask=matte)
        small = tile.resize((width, height), Image.Resampling.LANCZOS)
        ImageDraw.Draw(small).text(
            (4, 4),
            str(order[i] if stage == "loop" else i),
            fill="white",
            stroke_fill="black",
            stroke_width=1,
        )
        contact.paste(small, (k % cols * width, k // cols * height))
    output.parent.mkdir(exist_ok=True, parents=True)
    contact.save(output, quality=94)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--stage",
        default="painted",
        choices=["frames", "draft", "final", "painted", "loop"],
    )
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--width", type=int, default=260)
    parser.add_argument("--columns", type=int, default=5)
    args = parser.parse_args()
    if min(args.step, args.width, args.columns) < 1:
        parser.error("Expected positive sizes")
    sheet(args.job, args.stage, args.step, args.width, args.columns, args.output)
