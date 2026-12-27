"""Command line entry point for a resumable job."""

import argparse
import json
import sys
from pathlib import Path

from . import sound
from .background import normalize
from .engine import Cancelled, Engine, EngineError, Settings
from .presets import PRESETS
from .settings import ASPECTS, BRUSHES, TEXTURES
from .storage import atomic


def main(argv=None):
    parser = argparse.ArgumentParser(prog="boyau")
    sub = parser.add_subparsers(required=True)
    run = sub.add_parser("run")
    run.add_argument("video", type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument(
        "--subject",
        type=int,
        action="append",
        help="Track ID, repeat to combine. Defaults to the most persistent, largest subject.",
    )
    run.add_argument(
        "--draft-only",
        action="store_true",
        help="Stop after subject detection and print IDs",
    )
    run.add_argument("--quality", choices=["draft", "final"])
    run.add_argument("--mode", choices=["loop", "range", "pingpong"])
    run.add_argument("--style", choices=list(PRESETS))
    run.add_argument(
        "--look",
        action="store_true",
        help="Start from the effects recommended for the style, other options override them",
    )
    run.add_argument("--aspect", choices=ASPECTS)
    run.add_argument("--repeat", type=int)
    run.add_argument("--sound", metavar="none|source|PATH", default="none")
    run.add_argument("--background", metavar="#RRGGBB|PHOTO")
    run.add_argument("--background-paint", action=argparse.BooleanOptionalAction)
    run.add_argument("--brush", choices=BRUSHES)
    run.add_argument("--texture", choices=TEXTURES)
    run.add_argument("--palette", nargs="+", metavar="#RRGGBB")
    for name in (
        "start",
        "end",
        "fps",
        "contrast",
        "saturation",
        "edge",
        "mobile-scale",
        "texture-amount",
        "outline",
        "steady",
        "boil",
        "light",
        "ornament",
        "shadow",
        "herd-spread",
    ):
        run.add_argument("--" + name, type=float)
    for name in ("max-side", "loop-choice", "dab", "webp-quality", "hold", "herd"):
        run.add_argument("--" + name, type=int)
    args = parser.parse_args(argv)
    audio = None
    if args.sound not in ("none", "source"):
        audio = Path(args.sound)
        args.sound = "file"
    photo = None
    if args.background is not None and not args.background.startswith("#"):
        photo = Path(args.background)
        args.background = "photo"
    try:
        look = PRESETS[args.style or "steppe"]["look"] if args.look else {}
        settings = Settings.from_dict(
            look
            | {
                k: v
                for k, v in vars(args).items()
                if k in Settings.__dataclass_fields__ and v is not None
            }
        )
    except ValueError as e:
        parser.error(str(e))

    def progress(stage, i, n):
        print(
            f"\r{stage:10} {i}/{n}   ",
            file=sys.stderr,
            end="\n" if i == n else "",
            flush=True,
        )

    try:
        engine = Engine(args.out, settings, progress)
        if photo is not None:
            atomic(args.out / "background.jpg", normalize(photo))
        if audio is not None:
            atomic(args.out / "sound.m4a", sound.normalize(audio, args.out))
        state = engine.draft(args.video)
        if not args.draft_only:
            hero = max(
                state["subjects"],
                key=lambda s: (s["coverage"], s["bbox"][2] * s["bbox"][3]),
            )
            state = engine.finish(args.subject or [hero["id"]])
        print(json.dumps(state, ensure_ascii=False, indent=2))
    except (KeyboardInterrupt, Cancelled):
        return 130
    except EngineError as e:
        print(f"{e.code} — {e.message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
