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
  `texture_amount`, `outline`, `steady`, `boil`, `ornament` (0..1), `hold` (1..3, frames per drawing).
- `PRESETS[name]["look"]`: the effect values recommended for a style. The engine never applies them by itself.
- `boyau.engine.preview(root, settings, subjects, frame) -> bytes`: one frame as WebP with alpha, changes nothing on disk.
  It paints the frame alone, so strokes and ornament may lie slightly differently from the finished animation.
- `hold` changes the export only: entry j of the sequence shows entry j - j % hold, with its offset. Length and fps stay.
  In the atlas JSON a drawing shown again refers to the same `rect` and `page`.
