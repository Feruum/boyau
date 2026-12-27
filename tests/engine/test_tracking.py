import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from boyau import engine, follow, tracker
from boyau.engine import Engine, EngineError, Settings, dropped_part

from test_engine import ThresholdModel, video  # noqa: F401  (fixture)


def body():
    """A torso on two legs with an open gap between them."""
    m = np.zeros((200, 300), np.uint8)
    cv2.rectangle(m, (60, 50), (240, 110), 255, -1)
    cv2.rectangle(m, (70, 110), (100, 180), 255, -1)
    cv2.rectangle(m, (200, 110), (230, 180), 255, -1)
    return m


def test_compose_keeps_gap_and_paw():
    truth = body()
    candidate = truth.copy()
    candidate[150:180, 60:240] = 255  # a log kept between the legs
    candidate[110:, 195:235] = 0  # a missed leg
    out = follow.compose(truth, candidate)
    assert out[140, 150] == 0 and out[165, 150] == 0
    assert out[160, 215] == 255 and out[160, 85] == 255
    assert not follow.compose(truth * 0, candidate).any()


def test_repair_restores_a_lost_part_and_removes_a_loose_one():
    rng = np.random.default_rng(1)
    gray = cv2.GaussianBlur(rng.integers(0, 255, (200, 300), np.uint8), (5, 5), 1)
    truth = body()
    broken = truth.copy()
    broken[120:, 195:235] = 0
    broken[160:190, 130:170] = 255
    prob = truth.copy()
    prob[120:, 195:235] = 90
    prob[160:190, 130:170] = 150
    out, reasons = follow.repair(
        follow.Motion(gray.shape), gray, broken, prob, truth, [(gray, truth)] * 2
    )
    assert out[160, 215] > 127 and not out[175, 150]
    assert reasons == {"part_lost": True, "background_between": True}
    same, none = follow.repair(
        follow.Motion(gray.shape), gray, truth, truth, truth, [(gray, truth)] * 2
    )
    assert np.array_equal(same, truth) and not none


def test_recut_must_not_drop_an_agreed_part():
    mask = body()
    cv2.line(mask, (80, 50), (80, 2), 255, 5)  # a horn up to the frame edge
    candidate = body()
    assert dropped_part(mask, candidate, mask)
    assert not dropped_part(mask, candidate, candidate)
    assert not dropped_part(mask, mask, mask)


def test_seed_and_reprompt_choice():
    good = body()
    masks = [good] * 9
    masks[2] = np.zeros_like(good)
    scores = follow.reliability(
        9, masks.__getitem__, lambda i: good, lambda i: None
    )
    assert scores[2] == 0 and max(scores) > 0.9
    lost = [good] * 9
    lost[6] = np.zeros_like(good)
    extra = follow.doubtful(9, lost.__getitem__, masks.__getitem__, scores)
    assert len(extra) == 1 and 4 <= extra[0] <= 8 and extra[0] != 2
    prompt = follow.prompt(0, good, None)
    assert prompt["box"] == [60, 50, 181, 131] or prompt["box"][:2] == [60, 50]
    assert all(good[y, x] and label == 1 for x, y, label in prompt["points"])


def test_crops_follow_a_small_hero():
    boxes = [(10 + 120 * i, 40, 60, 40) for i in range(10)]
    out = follow.crops((720, 1280), boxes, [])
    assert out[0] != out[-1] and len({(r - x, b - y) for x, y, r, b in out}) == 1
    assert follow.crops((720, 1280), boxes, [(0, 1200, 700, 1)])[0] == [0, 0, 1280, 720]


@pytest.fixture
def fake_tracker(monkeypatch):
    jobs = []

    def track(job, cancelled, progress):
        jobs.append(json.loads(json.dumps(job)))
        for i, frame in enumerate(job["frames"]):
            image = cv2.imread(frame)
            mask = (image.max(axis=2) > 110).astype(np.uint8) * 255
            x, y = job["prompts"][0]["points"][0][:2]
            _, labels = cv2.connectedComponents(mask)
            mine = labels[y, x] if labels[y, x] else 1
            cv2.imwrite(f"{job['out']}/{i:05d}.png", np.uint8(labels == mine) * 255)
            progress(i + 1, len(job["frames"]))
        return True

    monkeypatch.setattr(tracker, "available", lambda mode: ["sam2.1-hiera-large"])
    monkeypatch.setattr(tracker, "track", track)
    return jobs


def test_tracked_job_and_clicks(tmp_path, video, fake_tracker):  # noqa: F811
    cfg = Settings(fps=10, end=0.8, mode="range", quality="final")
    job = tmp_path / "job"
    e = Engine(job, cfg)
    with pytest.raises(EngineError):
        e.set_points([])
    e.draft(video)
    state = e.finish([1])
    assert state["tracker"] == "sam2" and state["timing"]["final"] >= 0
    assert len(state["checks"]) == e.n and e.mask("final", 2, 1).any()
    assert len(fake_tracker) == 1 and fake_tracker[0]["clicks"] == []
    e.finish([1])
    assert len(fake_tracker) == 1
    click = {"subject": 1, "frame": 3, "x": 0.5, "y": 0.25, "positive": False}
    for bad in (
        {**click, "extra": 1},
        {**click, "subject": 9},
        {**click, "frame": e.n},
        {**click, "x": 1.5},
        {**click, "positive": 1},
    ):
        with pytest.raises(EngineError):
            e.set_points([bad])
    with pytest.raises(EngineError):
        e.set_points([click] * 201)
    e.set_points([click])
    e = Engine(job, cfg)
    assert e.finish([1])["points"] == [click]
    assert fake_tracker[-1]["clicks"] == [{"frame": 3, "points": [[80.0, 24.0, 0]]}]
    cfg.end = 0.6
    assert Engine(job, cfg).draft(video)["points"] == []


def test_tracker_failure_falls_back(tmp_path, video, monkeypatch):  # noqa: F811
    monkeypatch.setattr(tracker, "available", lambda mode: ["sam2.1-hiera-large"])
    monkeypatch.setattr(tracker, "track", lambda *a: False)
    e = Engine(tmp_path / "job", Settings(fps=10, end=0.6, quality="final"))
    e.draft(video)
    state = e.finish([1])
    assert state["tracker"] == "none" and "tracker_failed" in state["warnings"]
    assert e.mask("final", 0, 1).any()


def test_tracker_is_off_without_gpu_or_weights(monkeypatch, tmp_path):
    assert tracker.available("cpu") == []
    monkeypatch.setenv("BOYAU_MODELS", str(tmp_path))
    assert tracker.available("auto") == []


def test_rejected_gap_stays_open_and_sure_thin_limb_survives():
    prob = body()
    prob[105:180, 130:136] = 0
    narrow = body()
    narrow[110:180, 100:200] = 0
    filled = narrow.copy()
    filled[110:180, 101:108] = 255  # BiRefNet fills a narrow gap beside a leg
    assert follow.compose(narrow, filled)[140, 104] == 0
    cv2.line(prob, (240, 80), (290, 80), 255, 3)  # a thin tail
    assert follow.compose(prob, prob)[80, 270] > 200


def test_one_repair_does_not_hide_another_unresolved_part():
    gray = np.zeros((200, 300), np.uint8)
    truth = body()
    broken = truth.copy()
    broken[120:, 195:235] = 0
    broken[120:, 65:105] = 0
    prob = broken.copy()
    prob[120:181, 195:235] = 100  # half-seen: restored
    gray_prev = gray.copy()
    gray_prev[110:190, 60:110] = 200  # the other leg really changed: not restored
    _, reasons = follow.repair(
        follow.Motion(gray.shape),
        gray,
        broken,
        prob,
        broken,
        [(gray_prev, truth)] * 2,
    )
    assert reasons["part_lost"] is False


def test_window_holds_an_unusual_reach():
    boxes = [(100, 300, 60, 40)] * 60
    boxes[30] = (100, 300, 600, 40)
    assert follow.crops((720, 1280), boxes, [])[30] != [0, 0, 1280, 720]
    assert follow.crops((720, 1280), boxes, [], [30])[30] == [0, 0, 1280, 720]
    prob = np.zeros((100, 100), np.uint8)
    prob[40:60, 20:50] = 255
    assert follow.clipped(prob, [0, 0, 50, 100])
    assert not follow.clipped(prob, [0, 0, 60, 100])


def test_stalled_tracker_is_killed(tmp_path, monkeypatch):
    monkeypatch.setenv("BOYAU_TRACKER_TIMEOUT", "0.5")
    real = tracker.subprocess.Popen
    monkeypatch.setattr(
        tracker.subprocess,
        "Popen",
        lambda args, **kw: real(["sleep", "60"], **kw),
    )
    started = time.monotonic()
    assert not tracker.track({"out": str(tmp_path)}, lambda: False, lambda *a: None)
    assert time.monotonic() - started < 10


def test_model_process_dies_with_its_job():
    code = (
        "import os,subprocess,sys,time\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import sys,time; from boyau.device import die_with_parent; "
        "die_with_parent(int(sys.argv[1])); print(1, flush=True); time.sleep(60)', "
        "str(os.getpid())], stdout=subprocess.PIPE)\n"
        "child.stdout.readline()\n"
        "print(child.pid, flush=True)\n"
        "os._exit(0)\n"
    )
    pid = int(subprocess.check_output([sys.executable, "-c", code]))
    for _ in range(50):
        stat = Path(f"/proc/{pid}/stat")
        if not stat.exists() or stat.read_text().split(") ")[1][0] == "Z":
            break
        time.sleep(0.1)
    else:
        pytest.fail("orphan survived")


def test_failed_tracking_is_retried_and_clicks_reported(tmp_path, video, monkeypatch):  # noqa: F811
    calls = []
    monkeypatch.setattr(tracker, "available", lambda mode: ["sam2.1-hiera-large"])
    monkeypatch.setattr(tracker, "track", lambda *a: calls.append(1) and False)
    e = Engine(tmp_path / "job", Settings(fps=10, end=0.6, quality="final"))
    e.draft(video)
    e.set_points([{"subject": 1, "frame": 0, "x": 0.5, "y": 0.5, "positive": True}])
    assert e.state()["points_applied"] is False
    state = e.finish([1])
    assert state["points_applied"] is False and state["tracker_available"]
    e.finish([1])
    assert len(calls) == 2


def test_clearing_clicks_discards_tracked_masks(tmp_path, video, fake_tracker):  # noqa: F811
    e = Engine(tmp_path / "job", Settings(fps=10, end=0.6, mode="range"))
    e.draft(video)
    assert e.finish([1])["tracker"] == "none" and not fake_tracker
    before = e.mask("final", 2, 1)
    e.set_points([{"subject": 1, "frame": 0, "x": 0.5, "y": 0.5, "positive": False}])
    state = e.finish([1])
    assert state["tracker"] == "sam2" and state["points_applied"]
    e.set_points([])
    assert e.finish([1])["tracker"] == "none"
    assert np.array_equal(e.mask("final", 2, 1), before)


def test_cancelled_repaint_cannot_mix_styles(tmp_path, video):  # noqa: F811
    job = tmp_path / "job"
    cfg = Settings(fps=10, end=0.8, mode="range")
    engine_ = Engine(job, cfg)
    engine_.draft(video)
    engine_.finish([1])
    original = engine_.path("painted", 0, 1).read_bytes()
    seen = []
    gold = Settings(fps=10, end=0.8, mode="range", style="gold")
    with pytest.raises(engine.Cancelled):
        Engine(
            job,
            gold,
            progress=lambda stage, i, n: seen.append((stage, i)),
            cancelled=lambda: ("paint", 2) in seen,
        ).repaint()
    assert engine_.path("painted", 0, 1).read_bytes() != original
    Engine(job, cfg).repaint()
    assert engine_.path("painted", 0, 1).read_bytes() == original


def test_click_keeps_a_half_seen_paw_and_clears_a_patch():
    prob = body()
    prob[145:181, 70:101] = 0
    prob[165:181, 70:101] = 170  # a paw below the leg
    prob[145:165, 80:90] = 100  # joined only faintly
    assert follow.compose(prob, prob)[173, 85] == 0
    assert follow.compose(prob, prob, [(85, 173, True)])[173, 85] > 160
    patch = body()
    patch[70:90, 140:160] = 190
    assert follow.compose(patch, patch, [(150, 80, False)])[80, 150] < 100


def test_feature_cache_only_shares_identical_inputs():
    class Tensor:
        def untyped_storage(self):
            return self

        def nbytes(self):
            return 1

    class Predictor:
        def _get_image_feature(self, state, i, batch_size):
            if i not in state["cached_features"]:
                out = {"backbone_fpn": [Tensor()], "vision_pos_enc": [Tensor()]}
                state["cached_features"] = {i: (Tensor(), out)}
            return state["cached_features"][i][1]["backbone_fpn"][0]

    cache = tracker.Features(Predictor(), 5)

    def get(path, x):
        frames = tracker.Frames([path], [[x, 0, x + 20, 20]], 32, None)
        return cache({"images": frames, "cached_features": {}}, 0, 1)

    first = get("a", 0)
    assert get("a", 0) is first
    assert get("a", 1) is not first
    assert get("b", 0) is not first
    assert get("b", 0) is not get("b", 0)
    assert get("a", 0) is first
    assert cache.remaining == 0 and cache.hits == 2


def test_worker_reuse_crash_and_model_switch(monkeypatch):
    code = """
import json, sys
for line in sys.stdin:
    if json.loads(line).get("crash"):
        sys.exit(1)
    print("1 1")
    print('done {"counts":{"passes":1},"passes":0.25}', flush=True)
"""
    real = tracker.subprocess.Popen
    children = []

    def launch(args, **kw):
        assert all(p.poll() is not None for p in children)
        children.append(real([sys.executable, "-c", code], **kw))
        return children[-1]

    monkeypatch.setattr(tracker.subprocess, "Popen", launch)
    counts, timing, seen = {}, {}, []

    def run(model, crash=False):
        return tracker.track(
            {"model": model, "crash": crash}, lambda: False, lambda i, n: seen.append(i)
        )

    with tracker.session(timing, counts):
        assert run("a") and run("a") and len(children) == 1
        assert not run("a", True)
        assert run("a") and run("b")
    assert len(children) == 3 and children[-1].poll() is not None
    assert counts == {"passes": 4} and timing == {"final_track_passes": 1}
    assert seen == [1] * 4


def test_retry_progress_and_cut_cache(tmp_path, video, fake_tracker, monkeypatch):  # noqa: F811
    seen = []
    e = Engine(
        tmp_path / "job",
        Settings(fps=10, end=0.8, mode="range", quality="final"),
        progress=lambda stage, i, n: seen.append(i) if stage == "final" else None,
    )
    e.draft(video)
    monkeypatch.setattr(follow, "clipped", lambda *args: True)
    state = e.finish([1, 2])
    assert len(fake_tracker) == 4
    assert seen == sorted(seen) and seen[-1] == 4 * e.n
    assert state["final_counts"]["first"] == 2 * e.n
    assert state["timing"]["final_cut"] > 0 and state["timing"]["final_track"] > 0
    e.set_points([{"subject": 1, "frame": 0, "x": 0.1, "y": 0.5, "positive": True}])
    state = e.finish([1, 2])
    assert len(fake_tracker) == 6
    assert "first" not in state["final_counts"]


def test_cancel_during_warm_request(monkeypatch):
    code = """
import sys, time
sys.stdin.readline()
print('done {"counts":{}}', flush=True)
sys.stdin.readline()
time.sleep(60)
"""
    real = tracker.subprocess.Popen
    monkeypatch.setattr(
        tracker.subprocess, "Popen", lambda args, **kw: real([sys.executable, "-c", code], **kw)
    )
    with tracker.session({}, {}) as worker:
        assert tracker.track({}, lambda: False, lambda *a: None)
        proc = worker.proc
        assert not tracker.track({}, lambda: True, lambda *a: None)
        assert proc.poll() is not None
