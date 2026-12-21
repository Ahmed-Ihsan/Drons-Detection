"""Multi-target tracking state for the CVrobot HUD (Stage 2).

Before Stage 2, track_hud.py followed a single target: one Kalman filter,
one trail, and ``pick_target`` re-chose the most confident detection
whenever the followed ID vanished, so one high-confidence false detection
(a bird, a kite) could steal the target and reset the forecast.

This module keeps an independent :class:`TrackState` per tracker ID and a
primary-target policy with hysteresis:

- Every track has its own KalmanCV filter, trail, smoothed readout, box,
  confidence and lost counter. Camera-motion warp applies to all of them.
- The primary target (the one the HUD forecast and the pointing CSV
  describe) stays primary while it is alive. A challenger must beat the
  primary's confidence by ``challenger_margin`` sustained for
  ``challenger_sustain_s`` seconds before it takes over, so a single
  high-confidence false detection cannot steal the target. If the primary
  is lost for longer than ``primary_grace_s``, the best visible track
  takes over immediately. ``primary_id`` pins a manual choice whenever
  that ID is alive.
- All durations are in seconds and converted with the actual FPS, so
  behaviour is the same at 30 and 60 fps.
- Re-linking: when a track disappears and a *new* ID appears within the
  lost window near the lost track's predicted position with a similar box
  size, the old state (filter, trail, primary status) is reattached to
  the new ID instead of starting over. This is the common failure in the
  baseline (35 IDs for one drone in drone.mp4): the tracker drops the
  identity, not the drone.

No detector code lives here: detections arrive as plain tuples, which is
what makes the whole policy unit-testable with synthetic targets.
"""

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from common import pointing_angles
from predict_motion import KalmanCV

# A jump larger than this fraction of frame width for an existing ID is a
# different object wearing the same ID: reset that track (Stage 0 behaviour).
JUMP_FRACTION = 0.15
# Forecast/search display stops after this long without a detection, even
# though the state is kept longer for re-linking. Coasting further is
# guesswork (the old single-target code killed the filter at 1 s).
COAST_S = 1.0
SEARCH_S = 2.0
# Minimum filter updates before a forecast is drawn (unchanged from before).
FORECAST_MIN_UPDATES = 5


def frames_for_seconds(seconds, fps):
    """Convert a duration in seconds to whole frames at ``fps``.

    0 s stays 0 (feature off); any positive duration is at least 1 frame.
    """
    if seconds <= 0:
        return 0
    return max(1, round(seconds * fps))


@dataclass
class Detection:
    track_id: int
    conf: float
    box: tuple  # (x1, y1, x2, y2) pixels

    @property
    def center(self):
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)

    @property
    def size(self):
        return (max(self.box[2] - self.box[0], 1.0), max(self.box[3] - self.box[1], 1.0))


def detections_from_boxes(boxes):
    """Convert an Ultralytics ``boxes`` object to a list of Detection.

    Detections without a tracker ID (``boxes.id is None``) get ID -1, -2,
    ... by position so each still gets its own state for that frame; they
    cannot persist or be re-linked reliably, which matches the old
    behaviour of following ID -1.
    """
    if len(boxes) == 0:
        return []
    ids = boxes.id.int().tolist() if boxes.id is not None else [-(i + 1) for i in range(len(boxes))]
    return [Detection(int(tid), float(conf), tuple(float(v) for v in box))
            for tid, conf, box in zip(ids, boxes.conf.tolist(), boxes.xyxy.tolist())]


@dataclass
class TrackState:
    """Everything the HUD remembers about one target."""

    track_id: int
    trail_maxlen: int
    q: float = 1.0
    kf: KalmanCV = field(init=False)
    trail: deque = field(init=False)
    box: tuple = None
    conf: float = 0.0
    readout: dict = None  # smoothed pan/tilt/err/conf for the HUD strip
    pan: float = 0.0
    tilt: float = 0.0
    hits: int = 0
    lost_frames: int = 0
    last_seen_frame: int = -1
    created_frame: int = 0

    def __post_init__(self):
        self.kf = KalmanCV(q=self.q, r=2.0)
        self.trail = deque(maxlen=self.trail_maxlen if self.trail_maxlen > 0 else 1)

    @property
    def center(self):
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)

    @property
    def size(self):
        return (max(self.box[2] - self.box[0], 1.0), max(self.box[3] - self.box[1], 1.0))

    @property
    def predicted_center(self):
        return tuple(self.kf.x[:2]) if self.kf.x is not None else None

    def warp(self, A):
        """Move filter and trail into the current frame's coordinates."""
        if self.kf.x is not None:
            self.kf.warp(A)
            self.kf.predict()
        if self.trail:
            moved = cv2.transform(np.array([list(self.trail)], dtype=np.float32), A)[0]
            keep = self.trail.maxlen
            self.trail = deque((tuple(p) for p in moved.tolist()), maxlen=keep)

    def update(self, det, frame, frame_w, frame_h, hfov):
        t = det.center
        jump = bool(self.trail) and math.dist(self.trail[-1], t) > JUMP_FRACTION * frame_w
        if self.kf.x is None or jump:
            # Fresh identity or implausible jump: no straight line across
            # the frame between two unrelated detections.
            self.trail.clear()
            self.kf = KalmanCV(q=self.q, r=2.0)
            self.kf.init(np.array(t, float))
            self.readout = None
        else:
            self.kf.update(np.array(t, float))
        self.box = det.box
        self.conf = det.conf
        self.trail.append(t)
        self.hits += 1
        self.lost_frames = 0
        self.last_seen_frame = frame
        self.pan, self.tilt, err = pointing_angles(t, frame_w, frame_h, hfov)
        now = {"pan": self.pan, "tilt": self.tilt, "err": err, "conf": det.conf}
        # Smoothed so the readout digits do not flicker every frame.
        self.readout = now if self.readout is None else {
            k: self.readout[k] + 0.35 * (now[k] - self.readout[k]) for k in now}

    def forecast(self, lead_frames):
        if lead_frames <= 0 or self.kf.x is None or self.kf.updates < FORECAST_MIN_UPDATES:
            return None
        return self.kf.forecast(max(3, lead_frames))


class MultiTargetTracker:
    """Per-ID state, primary selection with hysteresis, and re-linking."""

    def __init__(self, fps, q=1.0, trail_s=1.5, lost_timeout_s=5.0,
                 primary_grace_s=1.0, challenger_margin=0.15,
                 challenger_sustain_s=0.5, primary_id=None,
                 relink_max_dist_frac=0.10, relink_size_ratio=2.0):
        self.fps = fps
        self.q = q
        self.trail_frames = frames_for_seconds(trail_s, fps)
        self.lost_timeout_frames = frames_for_seconds(lost_timeout_s, fps)
        self.primary_grace_frames = frames_for_seconds(primary_grace_s, fps)
        self.challenger_margin = challenger_margin
        self.challenger_sustain_frames = frames_for_seconds(challenger_sustain_s, fps)
        self.manual_primary_id = primary_id
        self.relink_max_dist_frac = relink_max_dist_frac
        self.relink_size_ratio = relink_size_ratio

        self.tracks = {}          # track_id -> TrackState
        self.primary_id = None
        self._challenger_id = None
        self._challenger_streak = 0
        self.relinks = 0          # count, for the run summary

    # -- re-linking -----------------------------------------------------
    def _relink_candidate(self, det, frame_w, matched_ids):
        """Best lost track this new detection plausibly continues, or None."""
        gate = self.relink_max_dist_frac * frame_w
        best, best_dist = None, None
        for tid, tr in self.tracks.items():
            if tid in matched_ids or tr.lost_frames < 1:
                continue  # still being seen, or already matched this frame
            if tr.lost_frames > self.lost_timeout_frames:
                continue
            pred = tr.predicted_center
            if pred is None:
                continue
            dist = math.dist(pred, det.center)
            if dist > gate:
                continue
            # Similar apparent size: a drone does not double in size while
            # briefly lost. Guards against reattaching to a bird nearby.
            ratio_w = det.size[0] / tr.size[0]
            ratio_h = det.size[1] / tr.size[1]
            lo, hi = 1.0 / self.relink_size_ratio, self.relink_size_ratio
            if not (lo <= ratio_w <= hi and lo <= ratio_h <= hi):
                continue
            if best_dist is None or dist < best_dist:
                best, best_dist = tr, dist
        return best

    # -- primary selection ----------------------------------------------
    def _best_visible(self, visible_ids, exclude=None):
        cands = [self.tracks[i] for i in visible_ids if i != exclude]
        return max(cands, key=lambda tr: tr.conf) if cands else None

    def _select_primary(self, visible_ids):
        # Manual pin wins whenever that ID is alive (seen within grace).
        if self.manual_primary_id is not None:
            manual = self.tracks.get(self.manual_primary_id)
            if manual is not None and manual.lost_frames <= self.primary_grace_frames:
                self.primary_id = self.manual_primary_id
                self._challenger_id, self._challenger_streak = None, 0
                return
        primary = self.tracks.get(self.primary_id)
        if primary is None:
            best = self._best_visible(visible_ids)
            self.primary_id = best.track_id if best else None
            self._challenger_id, self._challenger_streak = None, 0
            return
        if primary.lost_frames > self.primary_grace_frames:
            best = self._best_visible(visible_ids, exclude=primary.track_id)
            if best is not None:
                self.primary_id = best.track_id
                self._challenger_id, self._challenger_streak = None, 0
            return
        # Primary alive: a challenger must beat it clearly and sustainedly.
        challenger = self._best_visible(visible_ids, exclude=primary.track_id)
        if challenger is not None and challenger.conf >= primary.conf + self.challenger_margin:
            if challenger.track_id == self._challenger_id:
                self._challenger_streak += 1
            else:
                self._challenger_id, self._challenger_streak = challenger.track_id, 1
            if self._challenger_streak >= self.challenger_sustain_frames:
                self.primary_id = challenger.track_id
                self._challenger_id, self._challenger_streak = None, 0
        else:
            self._challenger_id, self._challenger_streak = None, 0

    # -- per-frame update -------------------------------------------------
    def update(self, frame, detections, A, frame_w, frame_h, hfov):
        """Advance one frame. ``A`` is the camera-motion affine (prev->now).

        Returns (visible_ids, relinked_pairs) where relinked_pairs is a
        list of (old_id, new_id) reattachments made this frame.
        """
        for tr in self.tracks.values():
            tr.warp(A)

        visible_ids = []
        matched = set()
        relinked = []
        # Existing IDs first, so a still-visible track is never stolen as a
        # re-link candidate for a different new ID in the same frame.
        pending_new = []
        for det in detections:
            tr = self.tracks.get(det.track_id)
            if tr is not None and det.track_id not in matched:
                tr.update(det, frame, frame_w, frame_h, hfov)
                matched.add(det.track_id)
                visible_ids.append(det.track_id)
            else:
                pending_new.append(det)
        for det in pending_new:
            if det.track_id in matched:
                continue  # duplicate ID in one frame; first detection wins
            old = self._relink_candidate(det, frame_w, matched)
            if old is not None:
                old_id = old.track_id
                del self.tracks[old_id]
                old.track_id = det.track_id
                self.tracks[det.track_id] = old
                if self.primary_id == old_id:
                    self.primary_id = det.track_id
                if self.manual_primary_id == old_id:
                    self.manual_primary_id = det.track_id
                relinked.append((old_id, det.track_id))
                self.relinks += 1
                tr = old
            else:
                tr = TrackState(det.track_id, trail_maxlen=self.trail_frames,
                                q=self.q, created_frame=frame)
                self.tracks[det.track_id] = tr
            tr.update(det, frame, frame_w, frame_h, hfov)
            matched.add(det.track_id)
            visible_ids.append(det.track_id)

        for tid in list(self.tracks):
            tr = self.tracks[tid]
            if tid not in matched:
                tr.lost_frames += 1
                if tr.lost_frames > self.lost_timeout_frames:
                    del self.tracks[tid]
                    if self.primary_id == tid:
                        self.primary_id = None

        self._select_primary(visible_ids)
        return visible_ids, relinked

    # -- outputs ----------------------------------------------------------
    def primary(self):
        return self.tracks.get(self.primary_id)

    def hud_state(self, frame, lead_s):
        """Renderer state: every active target, primary flagged.

        Forecast is drawn for the primary only (documented choice): the
        forecast ellipse is the pointing aid for the followed target, and
        drawing one per target would clutter the display and imply equal
        confidence in every track. Secondary targets get a muted reticle
        with ID/confidence tag and their trail.
        """
        lead_frames = frames_for_seconds(lead_s, self.fps)
        coast_frames = frames_for_seconds(COAST_S, self.fps)
        search_frames = frames_for_seconds(SEARCH_S, self.fps)
        targets = []
        for tr in self.tracks.values():
            is_primary = tr.track_id == self.primary_id
            seen = tr.lost_frames == 0
            targets.append({
                "id": tr.track_id,
                "is_primary": is_primary,
                "hit": seen,
                "box": tr.box,
                "t": tr.center if seen else tr.predicted_center,
                "conf": tr.conf,
                "readout": tr.readout,
                "trail": list(tr.trail),
                "forecast": (tr.forecast(lead_frames)
                             if is_primary and tr.lost_frames <= coast_frames else None),
                "search": (tr.predicted_center
                           if is_primary and not seen and tr.lost_frames <= search_frames else None),
            })
        # Draw secondaries first so the primary reticle ends up on top.
        targets.sort(key=lambda d: d["is_primary"])
        primary = self.primary()
        return {
            "frame": frame,
            "targets": targets,
            "primary_id": self.primary_id,
            "hit": bool(primary and primary.lost_frames == 0),
            "search": next((d["search"] for d in targets if d["is_primary"]), None),
            "forecast": next((d["forecast"] for d in targets if d["is_primary"]), None),
            "readout": primary.readout if primary else None,
            "id": self.primary_id,
        }

    def pointing_row(self, frame):
        """Primary-target row in the original *_hud_pointing.csv format.

        One row per frame, empty fields when the primary was not seen, so
        predict_motion.py's loader keeps working unchanged.
        """
        primary = self.primary()
        if primary is None or primary.lost_frames > 0:
            return [frame, "", "", "", "", "", ""]
        cx, cy = primary.center
        return [frame, primary.track_id, f"{primary.conf:.3f}", round(cx), round(cy),
                f"{primary.pan:.3f}", f"{primary.tilt:.3f}"]

    def all_tracks_rows(self, frame, visible_ids):
        """Rows for *_hud_tracks.csv: every target seen this frame."""
        rows = []
        for tid in visible_ids:
            tr = self.tracks[tid]
            cx, cy = tr.center
            rows.append([frame, tid, 1 if tid == self.primary_id else 0,
                         f"{tr.conf:.3f}", f"{cx:.1f}", f"{cy:.1f}",
                         f"{tr.pan:.3f}", f"{tr.tilt:.3f}"])
        return rows
