"""Decode untrusted audio separately from the final video mux."""

import json
import tempfile
from pathlib import Path

from .media import AUDIO_CODECS, CODECS, FORMATS, EngineError, run

LIMIT = 20 * 1024**2
STAGING = 16 * 1024**2
MAX_M4A = STAGING - 262144  # Leave space for the MP4 index.
FORMATS_AUDIO = "mp3,mov,aac,wav,ogg,flac"
AAC = ["-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"]
CLEAN = ["-map", "0:a:0", "-vn", "-sn", "-dn", "-map_metadata", "-1",
         "-map_metadata:s:a", "-1", "-map_chapters", "-1"]
FF = ["ffmpeg", "-nostdin", "-v", "error", "-filter_threads", "2"]


def reader(path, formats, codecs):
    return ["-v", "error", "-max_alloc", "67108864", "-protocol_whitelist", "file",
            "-max_pixels", "33554432", "-format_whitelist", formats,
            "-codec_whitelist", codecs, "-threads", "2",
            "-i", str(path.resolve())]


def probe(args):
    raw = run(["ffprobe", *args, "-select_streams", "a:0", "-show_entries",
               "stream=codec_name,duration", "-of", "json"], timeout=12)
    return next(iter(json.loads(raw)["streams"]), None)


def normalize(path, folder=None):
    try:
        if not path.is_file() or path.stat().st_size > LIMIT:
            raise ValueError
        # MOV may probe attached cover art. Only the first audio stream is mapped.
        args = reader(path, FORMATS_AUDIO, AUDIO_CODECS + ",png,mjpeg")
        info = probe(args)
        if not info or info["codec_name"] not in AUDIO_CODECS.split(","):
            raise ValueError
        # Count decoded samples, even for missing or misleading container durations.
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            target = Path(tmp) / "sound.m4a"
            run([*FF, "-xerror", *args, *CLEAN, "-af", "asetpts=N/SR/TB",
                 "-t", "601", "-fs", str(MAX_M4A), *AAC, target.name], tmp, 60)
            stored = probe(reader(target, "mov", "aac"))
            if not stored or not 0 < float(stored["duration"]) <= 600:
                raise ValueError
            if target.stat().st_size >= MAX_M4A:
                raise ValueError
            return target.read_bytes()
    except (OSError, EngineError, KeyError, ValueError) as exc:
        raise EngineError("sound", "Invalid audio file.") from exc


def mux(folder, cfg, count, source, start, span, cancel):
    frames = min(count * cfg.repeat, int(60 * cfg.fps))
    length = frames / cfg.fps
    args = [*FF, "-stream_loop", str(cfg.repeat - 1),
            *reader(folder / "cycle.mp4", "mov", "h264")]
    missing = False
    if cfg.sound != "none":
        track = folder / "track.wav"
        file = cfg.sound == "file"
        if file:
            inputs = reader(folder.parent / "sound.m4a", "mov", "aac")
            start, span = 0, length
        else:
            inputs = reader(source, FORMATS, CODECS + "," + AUDIO_CODECS)
            if cfg.end is not None:
                span = min(span, cfg.end - start)
        if probe(inputs):
            # Loop only the selected forward audio, even in ping-pong mode.
            run([*FF, "-ss", str(start), *inputs, *CLEAN,
                 "-t", str(min(span, length)), "-ar", "48000", "-ac", "2", "-c:a", "pcm_f32le",
                 track.name], folder, 60, cancel)
        if track.exists() and track.stat().st_size > 128:
            fade = min(.3, length)
            args += ["-stream_loop", "-1", *reader(track, "wav", "pcm_f32le"),
                     "-map", "0:v", "-map", "1:a", *AAC, "-af",
                     f"alimiter=limit=0.98:level=0:latency=1,afade=t=out:st={length-fade}:d={fade}"]
        elif file:
            raise EngineError("sound", "Invalid audio file.")
        else:
            missing = True
    run([*args, "-c:v", "copy", "-t", str(length), "-movflags", "+faststart",
         "video.mp4"], folder, 120, cancel)
    return missing
