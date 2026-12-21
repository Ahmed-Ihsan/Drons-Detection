"""Stage 2 synthetic tests: multi-target state, primary hysteresis,
re-linking, seconds-based timing, CSV outputs, HUD render.

No detector inference: detections are fabricated with known answers.
"""

import csv

import numpy as np
import pytest

import predict_motion
import track_hud
from common import adjusted_tracker_config
from tracking_state import (Detection, MultiTargetTracker, detections_from_boxes,
                            frames_for_seconds)

W, H, HFOV = 640, 360, 60.0
IDENTITY = np.array([[1.0, 0, 0], [0, 1.0, 0]])


def det(tid, cx, cy, conf=0.8, w=20, h=14):
    return Detection(tid, conf, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))


def feed(mgr, frame, dets, A=IDENTITY):
    return mgr.update(frame, dets, A, W, H, HFOV)


# -- seconds-based timing -------------------------------------------------

@pytest.mark.parametrize("fps,expected", [(30, 45), (60, 90), (24, 36)])
def test_trail_seconds_to_frames(fps, expected):
    assert frames_for_seconds(1.5, fps) == expected
    mgr = MultiTargetTracker(fps=fps, trail_s=1.5, lost_timeout_s=5.0)
    assert mgr.trail_frames == expected
    assert mgr.lost_timeout_frames == round(5.0 * fps)


def test_frames_for_seconds_zero_and_minimum():
    assert frames_for_seconds(0, 30) == 0
    assert frames_for_seconds(0.001, 30) == 1


def test_tracker_buffer_generated_from_seconds(tmp_path):
    cfg = tmp_path / "botsort.yaml"
    cfg.write_text("tracker_type: botsort\ntrack_buffer: 150 # old\nmatch_thresh: 0.8\n")
    out60 = adjusted_tracker_config(cfg, fps=60, buffer_s=5.0, out_dir=tmp_path)
    assert "track_buffer: 300" in out60.read_text()
    out30 = adjusted_tracker_config(cfg, fps=30, buffer_s=5.0, out_dir=tmp_path)
    assert "track_buffer: 150" in out30.read_text()
    assert adjusted_tracker_config(cfg, fps=30, buffer_s=None, out_dir=tmp_path) == cfg


# -- per-target state -------------------------------------------------------

def test_crossing_targets_keep_separate_states():
    mgr = MultiTargetTracker(fps=30)
    for f in range(40):
        # A moves right, B moves left; they cross around frame 20.
        feed(mgr, f, [det(1, 200 + 5 * f, 180, conf=0.8),
                      det(2, 400 - 5 * f, 180, conf=0.8)])
    a, b = mgr.tracks[1], mgr.tracks[2]
    assert a.center[0] > b.center[0]          # they really crossed
    assert a.kf.x[2] > 3 and b.kf.x[2] < -3  # opposite learned velocities
    assert a.hits == b.hits == 40
    assert len(a.trail) == 40 and len(b.trail) == 40
    assert mgr.primary_id == 1                # equal confidence: no stealing


def test_camera_warp_applies_to_every_track():
    mgr = MultiTargetTracker(fps=30)
    for f in range(10):
        feed(mgr, f, [det(1, 200, 180), det(2, 400, 180)])
    shift = np.array([[1.0, 0, 7.0], [0, 1.0, -3.0]])
    feed(mgr, 10, [], A=shift)  # camera moves, no detections
    for tid, x0 in ((1, 200), (2, 400)):
        px, py = mgr.tracks[tid].predicted_center
        assert px == pytest.approx(x0 + 7, abs=1.5)
        assert py == pytest.approx(180 - 3, abs=1.5)
        assert mgr.tracks[tid].trail[-1][0] == pytest.approx(x0 + 7, abs=0.1)


def test_jump_resets_only_that_track():
    mgr = MultiTargetTracker(fps=30)
    for f in range(10):
        feed(mgr, f, [det(1, 100 + f, 180), det(2, 400, 180)])
    feed(mgr, 10, [det(1, 500, 180), det(2, 400, 180)])  # ID 1 teleports
    assert mgr.tracks[1].hits == 11
    assert len(mgr.tracks[1].trail) == 1       # trail restarted
    assert len(mgr.tracks[2].trail) == 11      # other track untouched


def test_lost_track_expires_after_timeout():
    mgr = MultiTargetTracker(fps=30, lost_timeout_s=1.0)
    feed(mgr, 0, [det(1, 320, 180)])
    for f in range(1, 40):
        feed(mgr, f, [])
    assert mgr.tracks == {}
    assert mgr.primary_id is None


# -- primary selection with hysteresis --------------------------------------

def test_single_high_confidence_false_detection_cannot_steal():
    mgr = MultiTargetTracker(fps=30)
    for f in range(10):
        feed(mgr, f, [det(1, 320, 180, conf=0.6)])
    assert mgr.primary_id == 1
    feed(mgr, 10, [det(1, 320, 180, conf=0.6), det(99, 100, 80, conf=0.99)])
    assert mgr.primary_id == 1                  # one frame is not sustained
    for f in range(11, 20):
        feed(mgr, f, [det(1, 320, 180, conf=0.6)])
    assert mgr.primary_id == 1


def test_challenger_below_margin_never_steals():
    mgr = MultiTargetTracker(fps=30, challenger_margin=0.15)
    feed(mgr, 0, [det(1, 320, 180, conf=0.6)])
    for f in range(1, 60):
        feed(mgr, f, [det(1, 320, 180, conf=0.6), det(2, 100, 80, conf=0.70)])
    assert mgr.primary_id == 1                  # 0.70 < 0.60 + 0.15


def test_sustained_challenger_eventually_takes_over():
    mgr = MultiTargetTracker(fps=30, challenger_margin=0.15, challenger_sustain_s=0.5)
    feed(mgr, 0, [det(1, 320, 180, conf=0.6)])
    for f in range(1, 11):                      # 10 frames < 0.5 s sustain
        feed(mgr, f, [det(1, 320, 180, conf=0.6), det(2, 100, 80, conf=0.9)])
    assert mgr.primary_id == 1
    for f in range(11, 25):
        feed(mgr, f, [det(1, 320, 180, conf=0.6), det(2, 100, 80, conf=0.9)])
    assert mgr.primary_id == 2


def test_primary_switches_after_loss_grace():
    mgr = MultiTargetTracker(fps=30, primary_grace_s=1.0)
    for f in range(5):
        feed(mgr, f, [det(1, 320, 180, conf=0.9), det(2, 100, 80, conf=0.5)])
    assert mgr.primary_id == 1
    for f in range(5, 20):                      # primary lost 15 frames < grace
        feed(mgr, f, [det(2, 100, 80, conf=0.5)])
    assert mgr.primary_id == 1
    for f in range(20, 45):                     # lost beyond 1 s grace
        feed(mgr, f, [det(2, 100, 80, conf=0.5)])
    assert mgr.primary_id == 2


def test_manual_primary_id_pins_and_recovers():
    mgr = MultiTargetTracker(fps=30, primary_id=2, primary_grace_s=0.5)
    for f in range(5):
        feed(mgr, f, [det(1, 320, 180, conf=0.95), det(2, 100, 80, conf=0.4)])
    assert mgr.primary_id == 2                  # pinned despite lower conf
    for f in range(5, 40):                      # pinned target gone > grace
        feed(mgr, f, [det(1, 320, 180, conf=0.95)])
    assert mgr.primary_id == 1                  # auto fallback
    feed(mgr, 40, [det(1, 320, 180, conf=0.95), det(2, 100, 80, conf=0.4)])
    assert mgr.primary_id == 2                  # pin returns when it reappears


# -- re-linking ---------------------------------------------------------------

def _moving_primary(mgr, frames=15):
    for f in range(frames):
        feed(mgr, f, [det(1, 200 + 3 * f, 180, conf=0.8)])
    return frames  # next frame index


def test_relink_accepted_within_gate():
    mgr = MultiTargetTracker(fps=30)
    f = _moving_primary(mgr)
    hits_before = mgr.tracks[1].hits
    for i in range(10):                         # lost 10 frames, keeps moving
        feed(mgr, f + i, [])
    # Predicted position now ~200 + 3*(15+10); new ID appears there.
    visible, relinked = feed(mgr, f + 10, [det(7, 200 + 3 * 25, 180, conf=0.75)])
    assert relinked == [(1, 7)]
    assert mgr.primary_id == 7                  # primary status carried over
    assert mgr.tracks[7].hits == hits_before + 1
    assert len(mgr.tracks[7].trail) > 10        # trail preserved, not restarted
    assert 1 not in mgr.tracks


def test_relink_rejected_when_too_far():
    mgr = MultiTargetTracker(fps=30)
    f = _moving_primary(mgr)
    for i in range(5):
        feed(mgr, f + i, [])
    # Gate is 10% of 640 = 64 px from the predicted position (~260,180).
    visible, relinked = feed(mgr, f + 5, [det(7, 550, 180, conf=0.9)])
    assert relinked == []
    assert mgr.tracks[7].hits == 1              # fresh state
    assert 1 in mgr.tracks                      # old state still kept


def test_relink_rejected_when_size_differs():
    mgr = MultiTargetTracker(fps=30)
    f = _moving_primary(mgr)
    for i in range(5):
        feed(mgr, f + i, [])
    # Right place, but 5x the box size: not the same drone.
    visible, relinked = feed(mgr, f + 5, [det(7, 260, 180, conf=0.9, w=100, h=70)])
    assert relinked == []
    assert mgr.tracks[7].hits == 1


def test_relink_rejected_after_lost_timeout():
    mgr = MultiTargetTracker(fps=30, lost_timeout_s=1.0)
    f = _moving_primary(mgr)
    for i in range(60):                         # 2 s lost > 1 s timeout
        feed(mgr, f + i, [])
    assert mgr.tracks == {}                     # expired
    visible, relinked = feed(mgr, f + 60, [det(7, 300, 180, conf=0.9)])
    assert relinked == []
    assert mgr.tracks[7].hits == 1


def test_visible_track_is_not_a_relink_candidate():
    mgr = MultiTargetTracker(fps=30)
    for f in range(10):
        feed(mgr, f, [det(1, 320, 180, conf=0.8)])
    # A second drone appears right next to the visible primary: it must get
    # its own state, not steal the primary's.
    visible, relinked = feed(mgr, 10, [det(1, 320, 180, conf=0.8),
                                       det(2, 330, 180, conf=0.8)])
    assert relinked == []
    assert set(mgr.tracks) == {1, 2}
    assert mgr.primary_id == 1


# -- CSV outputs ----------------------------------------------------------------

def test_csv_rows_and_pointing_compatibility(tmp_path):
    mgr = MultiTargetTracker(fps=30)
    rows, track_rows = [], []
    for f in range(6):
        visible, _ = feed(mgr, f, [det(1, 320, 180, conf=0.9),
                                   det(2, 100, 80, conf=0.5)])
        rows.append(mgr.pointing_row(f))
        track_rows.extend(mgr.all_tracks_rows(f, visible))
    # Primary pointing row keeps the original 7-column format.
    assert rows[-1][1] == 1 and len(rows[-1]) == 7
    # All-tracks rows: both targets, exactly one flagged primary per frame.
    assert len(track_rows) == 12
    for f in range(6):
        frame_rows = [r for r in track_rows if r[0] == f]
        assert sorted(r[2] for r in frame_rows) == [0, 1]
    # predict_motion.load_track reads the pointing CSV unchanged.
    csv_path = tmp_path / "x_hud_pointing.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "track_id", "conf", "cx", "cy", "pan_deg", "tilt_deg"])
        w.writerows(rows)
    pos, ids = predict_motion.load_track(csv_path)
    assert pos.shape == (6, 2) and (ids == 1).all()
    assert pos[-1].tolist() == [320.0, 180.0]


def test_pointing_row_empty_when_primary_lost():
    mgr = MultiTargetTracker(fps=30)
    feed(mgr, 0, [det(1, 320, 180)])
    feed(mgr, 1, [])
    assert mgr.pointing_row(1) == [1, "", "", "", "", "", ""]
    assert mgr.all_tracks_rows(1, []) == []


# -- HUD render + detection conversion -------------------------------------------

def test_hud_render_two_targets_smoke():
    mgr = MultiTargetTracker(fps=30)
    for f in range(15):
        feed(mgr, f, [det(1, 250 + 3 * f, 180, conf=0.9),
                      det(2, 450 - 2 * f, 120, conf=0.5)])
    renderer = track_hud.Renderer(W, H, scale=2.0, hfov=HFOV, fps=30,
                                  title="Drone tracking", subtitle="test",
                                  source_name="synthetic", lead=1.0)
    img = renderer.draw(np.zeros((H, W, 3), np.uint8), mgr.hud_state(14, lead_s=1.0))
    assert img.shape == (720, 1280, 3)
    assert img.max() > 0  # overlay actually drew something


def test_forecast_only_for_primary():
    mgr = MultiTargetTracker(fps=30)
    for f in range(15):
        feed(mgr, f, [det(1, 250 + 3 * f, 180, conf=0.9),
                      det(2, 450, 120, conf=0.5)])
    state = mgr.hud_state(14, lead_s=1.0)
    by_id = {t["id"]: t for t in state["targets"]}
    assert by_id[1]["forecast"] is not None
    assert by_id[2]["forecast"] is None
    assert state["forecast"] is not None


class _FakeArray:
    def __init__(self, values):
        self._values = values

    def int(self):
        return _FakeArray([int(v) for v in self._values])

    def tolist(self):
        return list(self._values)


class _FakeBoxes:
    def __init__(self, ids, confs, xyxy):
        self.id = _FakeArray(ids) if ids is not None else None
        self.conf = _FakeArray(confs)
        self.xyxy = _FakeArray(xyxy)

    def __len__(self):
        return len(self.conf.tolist())


def test_detections_from_boxes_with_and_without_ids():
    dets = detections_from_boxes(_FakeBoxes([3, 4], [0.9, 0.5],
                                            [[0, 0, 10, 10], [20, 20, 40, 34]]))
    assert [d.track_id for d in dets] == [3, 4]
    assert dets[1].center == (30.0, 27.0)
    anon = detections_from_boxes(_FakeBoxes(None, [0.9, 0.5],
                                            [[0, 0, 10, 10], [20, 20, 40, 34]]))
    assert [d.track_id for d in anon] == [-1, -2]
    assert detections_from_boxes(_FakeBoxes([], [], [])) == []


def test_track_hud_stage2_cli_defaults_and_validation():
    args = track_hud.parse_args([])
    assert args.trail_s == 1.5 and args.lost_timeout_s == 5.0
    assert args.primary_id is None and args.tracker_buffer_s == 5.0
    args = track_hud.parse_args(["--primary-id", "7", "--trail-s", "2"])
    assert args.primary_id == 7 and args.trail_s == 2.0
    for bad in (["--challenger-margin", "2"], ["--lost-timeout-s", "0"],
                ["--trail-s", "-1"], ["--tracker-buffer-s", "-5"]):
        with pytest.raises(SystemExit):
            track_hud.parse_args(bad)
