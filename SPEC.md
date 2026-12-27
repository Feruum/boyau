# Boyau: video in, painted animation out

A public web service (runs locally first, must be deployable) and a CLI over one engine.
A visitor uploads a short video, chooses a time range and the moving hero, and gets a painted,
background-free, frame-by-frame animation. Reference look: docs/legacy/paint.py (square Kuwahara dabs,
colours pushed outward under the edge, graded palette). Interface languages: Russian (default) and Kazakh.

## Stages of a job
1. probe + extract: ffprobe validation, chosen range, chosen fps (default 12.5), max working side.
2. mask, draft: isnet-general-use and u2net_human_seg, fast.
3. subjects: connected regions tracked through time; stable ids; two or more heroes get separate masks.
4. mask, final: birefnet-general-lite on a crop around the tracked hero (padding, never clipped by the crop).
   onnxruntime with enable_cpu_mem_arena=False and enable_mem_pattern=False (this cut 88 s/frame to 19 s here).
4a. track (NVIDIA only): SAM 2.1 video tracker with memory, in its own process so that only one model is on the card.
   Prompted from the most reliable frames and from visitor clicks, both directions, prompted again where it lost the hero.
   It decides what belongs to the hero; BiRefNet only sharpens the edge in a narrow band. Neighbouring frames,
   moved by optical flow, give back a lost limb and remove one-frame leftovers. Without a card or weights the
   job runs as before, without this stage.
5. quality check: per frame scores for area jump, contour jump, holes, detached scraps, crop-edge contact, empty mask.
   Suspicious frames are recut automatically (wider crop, better model), then flagged for the visitor if still bad.
   Temporal smoothing must not smear fast limbs.
6. loop: find the best cycle of a repeating motion (aligned silhouettes and image, minimum length, drift removed);
   return ranked candidates with a score, or "no good loop" honestly. Modes: loop, whole range, ping-pong.
7. paint: presets plus controls (dab size, palette, contrast, edge). Stable between frames: no flicker of grading,
   palette statistics computed over the whole clip, not per frame.
8. export: sprite sheet or packed atlas WebP desktop + mobile with JSON metadata (never wider than 4096 px),
   PNG sequence ZIP, transparent WebM (VP9 alpha), GIF or animated WebP preview, a self-contained HTML demo player.

Everything is resumable: each stage writes to the job folder, keyed by its settings, and a changed setting reruns
only the later stages. An edited mask reruns only that frame's painting and the export.

## Layout
boyau/            Python 3.12 package: engine, no web imports
boyau/cli.py      `boyau run video.mp4 --start 1 --end 4 --quality draft|final --mode loop --style steppe --out dir`
boyau/server/     FastAPI app, SQLite job store, separate worker process
web/              plain HTML, CSS, ES modules, no build step
tests/            pytest; tests/media holds local clips (not committed)

## Service rules
- Anonymous visitors; signed http-only session cookie; unguessable job ids; a job is visible only to its session.
- Global queue, one heavy job at a time by default (configurable), queue position shown, cancel works mid-frame-loop.
- Limits, all configurable: file size, range length, resolution, frames, jobs per session and per IP, disk quota.
- Uploads are hostile: check with ffprobe, only local file protocol, a demuxer/codec allow list, timeouts and
  resource limits on every ffmpeg call, no user string in a shell or a path, no pickle, safe error texts.
- Files are deleted after a set time (default 24 h) and on request. No tracking. Visitor confirms they may use the video.
- CSRF protection, security headers, upload streamed to disk, results served with safe headers and range support.
- Worker crash or restart: the job resumes or fails clearly, never hangs.
- No accounts, payments or public deployment in this version.

## Machine
16 threads, 15 GB RAM with about 2–5 GB free, an NVIDIA RTX 4060 Laptop GPU with 8 GB VRAM (driver 620.85). Prefer CUDA with a 6 GiB arena and automatic CPU fallback. Models are in ~/.rembg/models. Peak memory matters:
stream frames, never load a whole clip at full size; one model in memory at a time. Never run two heavy jobs together.
All dependencies must have licences that allow a commercial service (no AGPL, no non-commercial weights); list them in
docs/LICENSES.md with model sources.
