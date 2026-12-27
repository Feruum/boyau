"""Show a finished job on a cream background as MP4 and as a sheet of every frame.

python scripts/showcase.py JOB out.mp4 [--source] [--sheet frames.jpg]
"""

import argparse
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw

CREAM = (236, 226, 205, 255)


def frames(job):
    order = json.loads((job / "export/desktop.json").read_bytes())["frames"]
    with ZipFile(job / "export/frames.zip") as archive:
        for j, i in enumerate(order):
            with archive.open(f"{j:05d}.png") as stream, Image.open(stream) as im:
                tile = Image.new("RGBA", im.size, CREAM)
                tile.alpha_composite(im.convert("RGBA"))
            yield i, tile.convert("RGB")


def video(job, output, width, source, repeat):
    state = json.loads((job / "state.json").read_bytes())
    fps = state["frames"]["fps"]
    pictures = []
    for i, tile in frames(job):
        w = width or tile.width
        tile = tile.resize(
            (w, round(tile.height * w / tile.width / 2) * 2), Image.Resampling.LANCZOS
        )
        if source:
            with Image.open(job / f"frames/{i:05d}.jpg") as im:
                top = im.resize((w, round(im.height * w / im.width / 2) * 2))
            stack = Image.new("RGB", (w, top.height + tile.height), CREAM[:3])
            stack.paste(top, (0, 0))
            stack.paste(tile, (0, top.height))
            tile = stack
        pictures.append(tile.tobytes())
        size = tile.size
    encoder = subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
            "-framerate", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
        ],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    for _ in range(repeat):
        for data in pictures:
            encoder.stdin.write(data)
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("ffmpeg failed")


def sheet(job, output, columns=4, width=480):
    tiles = list(frames(job))
    # One common crop keeps the hero as large as possible and the motion readable.
    boxes = []
    for _, tile in tiles:
        mask = tile.convert("L").point(lambda v: 255 if abs(v - 226) > 6 else 0)
        boxes.append(mask.getbbox())
    boxes = [b for b in boxes if b]
    box = (
        max(0, min(b[0] for b in boxes) - 10),
        max(0, min(b[1] for b in boxes) - 10),
        min(tiles[0][1].width, max(b[2] for b in boxes) + 10),
        min(tiles[0][1].height, max(b[3] for b in boxes) + 10),
    )
    height = round(width * (box[3] - box[1]) / (box[2] - box[0]))
    rows = (len(tiles) + columns - 1) // columns
    out = Image.new("RGB", (width * columns, height * rows), CREAM[:3])
    for k, (i, tile) in enumerate(tiles):
        small = tile.crop(box).resize((width, height), Image.Resampling.LANCZOS)
        ImageDraw.Draw(small).text((5, 4), str(i), fill=(150, 20, 20))
        out.paste(small, (k % columns * width, k // columns * height))
    out.save(output, quality=92)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int)
    parser.add_argument("--source", action="store_true", help="source on top")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--sheet", type=Path)
    args = parser.parse_args()
    video(args.job, args.output, args.width, args.source, args.repeat)
    if args.sheet:
        sheet(args.job, args.sheet)
