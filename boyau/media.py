"""Bounded local video IO. No shell, user-controlled filter expressions or URL inputs."""

import itertools
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

AUDIO_CODECS = ("aac,mp3,mp3float,vorbis,opus,flac,pcm_u8,pcm_s16le,pcm_s24le,"
          "pcm_s32le,pcm_f32le,pcm_f64le")
FORMATS = "mov,matroska,webm,avi"
CODECS = "h264,hevc,vp8,vp9,av1,libdav1d,mpeg4,mjpeg,prores"


class EngineError(Exception):
    def __init__(self, code, message):
        self.code, self.message = code, message
        super().__init__(message)


class Cancelled(Exception):
    pass


def run(args, cwd=None, timeout=30, cancel=lambda: False):
    command = [
        "prlimit",
        "--as=2147483648",
        f"--cpu={timeout * 2}",
        "--fsize=1073741824",
        "--nofile=128",
        "--core=0",
        "--",
        *args,
    ]
    try:
        with subprocess.Popen(
            command,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as proc:
            try:
                for _ in range(timeout * 4):
                    if cancel():
                        raise Cancelled()
                    try:
                        data, _ = proc.communicate(timeout=0.25)
                        if proc.returncode:
                            raise EngineError("media", "Video processing failed.")
                        return data
                    except subprocess.TimeoutExpired:
                        continue
                raise EngineError("timeout", "Video processing timed out.")
            finally:
                if proc.poll() is None:
                    proc.kill()
    except OSError as exc:
        raise EngineError("media", "Media tools unavailable.") from exc


def source(video):
    path = Path(video).resolve()
    if not path.is_file():
        raise EngineError("input", "Invalid video.")
    return [
        "-v",
        "error",
        "-max_alloc",
        "268435456",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        FORMATS,
        "-codec_whitelist",
        CODECS + "," + AUDIO_CODECS,
        "-threads",
        "2",
        "-max_pixels",
        "33554432",
        "-i",
        str(path),
    ]


def probe(video):
    raw = run(
        [
            "ffprobe",
            *source(video),
            "-select_streams",
            "v:0",
            "-show_entries",
            (
                "stream=width,height,avg_frame_rate,r_frame_rate,duration,codec_name,pix_fmt:"
                "stream_tags=alpha_mode:format=duration"
            ),
            "-of",
            "json",
        ],
        timeout=12,
    )
    try:
        obj = json.loads(raw)
        s = obj["streams"][0]
        w, h = s["width"], s["height"]
        rate = s.get("avg_frame_rate", "0/0")
        fps = float(Fraction(s["r_frame_rate"] if rate in ("0/0", "0/1") else rate))
        duration = float(s.get("duration", obj["format"].get("duration")))
        codec = s["codec_name"]
        if (
            codec not in CODECS.split(",")
            or min(w, h) < 2
            or max(w, h) > 16384
            or w * h > 33554432
            or not 0 < fps <= 1000
            or not 0 < duration <= 86400
        ):
            raise ValueError
        alpha = s.get("pix_fmt", "").startswith(
            ("yuva", "rgba", "bgra", "argb", "abgr", "gbrap", "ya")
        )
        return {
            "width": w,
            "height": h,
            "fps": fps,
            "duration": duration,
            "codec": codec,
            "has_alpha": alpha or str(s.get("tags", {}).get("alpha_mode")) == "1",
        }
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        ZeroDivisionError,
        OverflowError,
    ) as exc:
        raise EngineError("invalid_video", "Unsupported or damaged video.") from exc


def extract(video, folder, cfg, cancel):
    info = probe(video)
    duration = min(cfg.end or info["duration"], info["duration"]) - cfg.start
    if duration <= 0 or duration * cfg.fps > 3600:
        raise EngineError("range", "Invalid or excessive frame range.")
    side = cfg.max_side
    vf = (
        f"fps={cfg.fps}:round=up,scale=w='min(iw,{side})':h='min(ih,{side})':"
        "force_original_aspect_ratio=decrease:force_divisible_by=2"
    )
    run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-filter_threads",
            "2",
            "-ss",
            str(cfg.start),
            *source(video),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-t",
            str(duration),
            "-frames:v",
            str(math.ceil(duration * cfg.fps)),
            "-vf",
            vf,
            "-q:v",
            "2",
            "-threads",
            "2",
            "-start_number",
            "0",
            "%05d.jpg",
        ],
        folder,
        180,
        cancel,
    )


def longest_shot(folder, count, guard):
    """Hard cuts require both widespread change and a local temporal outlier."""
    import cv2
    import numpy as np

    from .storage import read

    prev = None
    scores = [0.0]
    coverage = [0.0]
    for i in range(count):
        guard()
        thumb = cv2.resize(
            read(folder / f"{i:05d}.jpg"), (64, 36), interpolation=cv2.INTER_AREA
        )
        if i:
            diff = cv2.absdiff(thumb, prev).mean(2)
            scores.append(diff.mean())
            coverage.append((diff > 20).mean())
        prev = thumb
    cuts = []
    for i in range(1, count):
        baseline = np.median(scores[max(1, i - 4) : i] + scores[i + 1 : i + 5] or [0])
        if coverage[i] > 0.53 and scores[i] > max(27, 2.7 * baseline):
            cuts.append(i)
    bounds = [0, *cuts, count]
    start, end = max(itertools.pairwise(bounds), key=lambda ab: ab[1] - ab[0])
    for i in range(count):
        path = folder / f"{i:05d}.jpg"
        if not start <= i < end:
            path.unlink()
        elif start:
            path.rename(folder / f"{i - start:05d}.jpg")
    return start, end, cuts
