# Contract between boyau (engine) and boyau.server / web

Engine, importable without any web package:

    from boyau.engine import Engine, Settings, Cancelled, EngineError
    eng = Engine(job_dir: Path, settings: Settings, progress=callable(stage: str, done: int, total: int), cancelled=callable() -> bool)
    eng.probe(video: Path) -> dict          # width, height, fps, duration, has_alpha, codec
    eng.draft(video: Path) -> dict          # extract, draft masks, subjects; returns state
    eng.finish(subjects: list[int]) -> dict # final masks, check, loop, paint, export; returns state
    eng.edit_mask(subject: int, frame: int, png: Path) -> None   # 8-bit gray, frame size
    eng.repaint() -> dict                   # after edited masks or changed style, loop, export settings
    eng.state() -> dict

Settings: dataclass with from_dict (strict validation, unknown keys rejected) and to_dict:
start, end (seconds), fps, max_side, quality ("draft"|"final"), mode ("loop"|"range"|"pingpong"),
loop_choice (int), style (preset name), dab, contrast, saturation, edge, palette (null or list of 3-6 "#rrggbb"),
mobile_scale, webp_quality.

State is also written atomically to job_dir/state.json:
{stage, device, shot, frames:{count,width,height,fps}, subjects:[{id,color,bbox,coverage}],
 checks:[{subject,frame,score,reasons:[...],fixed:bool,flagged:bool}],
 loops:[{start,end,score}], loop_choice, exports:[{name,kind,path,bytes,width,height}], warnings:[...]}

Files: frames/00000.jpg; masks/draft/S/00000.png; masks/final/S/00000.png; masks/edited/S/00000.png;
painted/S/00000.png (RGBA); preview/00000.jpg (max side 480); export/*.
Stage names in order: extract, draft, subjects, final, check, loop, paint, export. EngineError has .code and a safe .message.
Presets: steppe (site look), gold, night, ink, poster. Names and labels RU/KK come from boyau.presets.PRESETS.

Additional state fields (additive, existing settings unchanged)

- `device` is null before inference, then `cpu`, `cuda` or `mixed` for a job using both.
  Cached results retain their device. `cuda_fallback` in warnings means automatic recovery on CPU.
- `shot` contains `start`, `end` (exclusive) and `cuts` in sampled frame indices relative
  to the requested range. A `shot_change` warning means only the longest shot was kept.
  The first frame of that shot is frame 0 for every downstream file and API.

Hero clicks (additive)

- `eng.set_points(points: list[dict]) -> None`: replaces all clicks; each is {subject:int, frame:int, x:float, y:float, positive:bool},
  x and y are 0..1 of the frame. Validated, at most 200, unknown keys rejected. Stored in state as `points`.
- After it, `eng.finish(subjects)` recomputes masks (tracker, edge), check, loop, paint and export. Hand-edited masks are kept.
- State `tracker`: "sam2" (name of the model used) or "none" when the job ran without it (no GPU or weights missing).
- State `timing`: {stage: seconds} measured for the last run of each stage.
  Optional details for the last `final` run overlap and must not be added together.
  - `final_cut` and `final_track` are wall times including setup, retries and shutdown.
  - `final_cut_start`, `final_cut_load`, `final_cut_infer` measure CUDA process startup,
    ONNX session creation and inference (including transfer). `final_cut_io` includes
    prefetched input decoding and mask/stamp writes. `final_first`, `final_wide`,
    `final_full` time recuts at each padding, including lazy model setup.
  - `final_track_start`, `final_track_load` measure child startup and SAM imports/build.
    `final_track_passes` includes prompts and propagation for all completed requests,
    including retries. `final_track_propagate` and `final_track_clicks` time initial
    and click propagation. `final_track_read`, `final_track_decode`, `final_track_write`
    measure parent mask reads, child crop preprocessing and probability PNG writes.
- State `final_counts` gives recuts by padding (`first`, `wide`, `full`), successful tracker
  requests (`passes`), model loads (`loads`) and shared feature cache hits / encoder
  runs (`hits`, `misses`), and retries without the cache after CUDA OOM (`oom_retries`).
  Missing counts are zero. Failed child requests contribute
  to wall time only. A cached final stage retains the previous measurements.
- Check reasons are stable codes; new ones: `part_lost`, `background_between`, `collapse`, `cut_by_frame` (source crops the hero, not an engine fault).
- State `tracker_available`: bool, whether clicks can be used on this machine now (weights and GPU present). Separate from `tracker`, the model used in the last run.
- State `points_applied`: bool, whether the last masks were computed with the stored clicks.
- `warnings` from eng.draft and eng.finish are passed to the visitor unchanged by the worker (`shot_change`, `cuda_fallback`, `no_good_loop`, `tracker_failed`: the tracker could not run, the job used the earlier
  method and the next eng.finish tries again).
- Environment: BOYAU_TRACKER (auto, none, sam2.1-hiera-large, sam2.1-hiera-base-plus), BOYAU_TRACKER_TIMEOUT (seconds
  without progress, default 180).
- A draft that changes the frames (range, fps, size) clears `points`.

Effects (additive, the defaults leave the classic picture unchanged)

- Settings: `brush` ("classic"|"flow"|"strokes"|"watercolor"), `texture` ("none"|"paper"|"canvas"|"grain"|"impasto"|"felt"),
  `texture_amount`, `outline`, `steady`, `boil`, `ornament`, `light` (0..1), `hold` (1..3, frames per drawing).
- `PRESETS[name]["look"]`: the effect values recommended for a style. The engine never applies them by itself.
- `boyau.engine.preview(root, settings, subjects, frame) -> bytes`: one frame as WebP with alpha, changes nothing on disk.
  It paints the frame alone, so strokes and ornament may lie slightly differently from the finished animation.
- `hold` changes the export only: entry j of the sequence shows entry j - j % hold, with its offset. Length and fps stay.
  In the atlas JSON a drawing shown again refers to the same `rect` and `page`.

## Backgrounds

- `background` defaults to null. A six-digit hex colour (`"#rrggbb"`) or `"photo"` adds
  `export/video.mp4` (kind `mp4`, H.264, yuv420p, even dimensions, faststart).
  The MP4 uses the PNG sequence including padding, translations and holds.
  Returning to null removes the MP4. Transparent exports are shared across backgrounds.
- `background_paint` (boolean, default true) uses the hero's brush and dab size once
  on the centred cover crop, with softer contrast, a slight blur and the photo's colours.
  `shadow` (0..1, default 0) affects only the composite. These settings affect export only.
- PUT raw JPEG, PNG or WebP bytes to `/api/jobs/{id}/background` with the session CSRF
  token while idle (12 MiB, 40,000,000 pixels). The server or CLI applies EXIF orientation,
  strips metadata and stores an RGB JPEG at `job_dir/background.jpg`, longest side ≤1920.
  PUT returns 200 and does not enqueue work. Follow with POST `op: repaint` and
  `settings.background: "photo"`. The applied crop is available at `file/backdrop/0`.

Herd (additive, the default 1 leaves every export unchanged)

- Settings: `herd` (1..12 copies) and `herd_spread` (0..1). They rerun the export only.
- frames.zip, animation.webm, preview.webp, demo.html and video.mp4 show the whole group on a larger canvas.
- Atlases keep single sprites. Their JSON gains `hold` and `copies`: [{offset:[x,y], scale, phase, order, fade}], drawn in
  list order, far to near. To rebuild frame j, take for each copy the sprites of entry (j - j % hold + phase) modulo the
  number of entries rounded up to a multiple of `hold`. A sprite goes to offset + sprite.offset * scale, resized by
  scale, its colours moved toward white by fade.
- `GET /api/jobs/{id}/file/playback/{index}`: the exported WebM or MP4 with a video content type, for the page player.

## Social video

Only with a background, these settings affect video.mp4. Defaults preserve the export key and bytes.

- `aspect` defaults to null (existing canvas). "9:16", "1:1" and "16:9" produce
  1080×1920, 1080×1080 and 1920×1080. One transform fits the union of visible
  poses, at most 2×. The photo covers the output independently.
- `repeat` is an integer from 1 (default) to 20. Repeated playback stops at 60 s.
- `sound` is "none" (default), "source" or "file". Source starts at
  start + (shot.start + first exported frame) / fps and loops the forward excerpt.
  Missing source audio gives a silent MP4 and warning `no_audio`. File playback
  starts at zero. Audio loops to fit, fading over the final 0.3 s (AAC stereo, 48 kHz, 160 kb/s).
- PUT raw MP3, M4A/AAC, WAV, Ogg/Opus or FLAC to `/api/jobs/{id}/sound`
  (20 MiB, 600 s, same session, CSRF and idle rules as background).
  Stores audio alone in sound.m4a. Follow with POST repaint and `sound: "file"`.
