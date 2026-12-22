"""Distance-based drone tracking and target following.

A small, distant drone is about 10 px wide and can move half its width or more between frames, so its
boxes barely overlap and overlap-based trackers (BoT-SORT, ByteTrack) drop it. Here a detection is
matched by its distance from where a Kalman filter expects the drone, after removing camera motion.

DistanceTracker   detections -> boxes with stable track IDs
TargetFollower    boxes with IDs -> the one target to point at, with its trail and forecast
"""

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from predict_motion import CameraMotion, KalmanCV

DISTANCE = "distance"  # --tracker value that selects DistanceTracker instead of an Ultralytics YAML
MEASUREMENT_NOISE_PX = 2.0
GATE_SIGMA = 3.0
GATE_MAX_FRACTION = 0.15  # of the frame width: a longer hop between frames is another object or a cut


@dataclass(frozen=True)
class TrackedBox:
    id: int | None  # None: detected, but the tracker has not assigned an identity
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2

    @property
    def center(self):
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def size(self):
        x1, y1, x2, y2 = self.box
        return math.sqrt(max(x2 - x1, 1.0) * max(y2 - y1, 1.0))


def gate_radius(kf, size, frame_w):
    """How far (px) from the filter's prediction a detection may be and still be the same drone.

    Grows with the filter's uncertainty, so it is wide for a new or briefly lost drone and tight for a
    steady one. One box size is added because the box centre itself wanders by a fraction of the box.
    """
    S = kf.P[:2, :2] + kf.R
    sigma = math.sqrt(max(np.linalg.eigvalsh(S)[-1], 0.0))
    return min(GATE_SIGMA * sigma + size, GATE_MAX_FRACTION * frame_w)


def distance_to(kf, box):
    return math.dist(kf.x[:2], box.center)


def drop_duplicates(detections):
    """Keep the most confident of any boxes centred on the same drone.

    YOLO26 runs without NMS and sometimes puts two boxes on a tiny drone; each would start its own track.
    """
    kept = []
    for d in sorted(detections, key=lambda d: -d.conf):
        if all(math.dist(d.center, k.center) > max(d.size, k.size) for k in kept):
            kept.append(d)
    return kept


@dataclass(eq=False)
class _Track:
    kf: KalmanCV
    size: float
    id: int | None = None  # given on confirmation, so discarded false alarms use up no IDs
    hits: int = 1
    lost: int = 0


class DistanceTracker:
    """Assigns track IDs by predicted-position distance instead of box overlap."""

    def __init__(self, fps, frame_w, q=1.0, new_conf=0.4, confirm_hits=3, max_lost_s=2.0, max_size_ratio=3.0):
        self.frame_w, self.q = frame_w, q
        self.new_conf = new_conf  # weaker detections may continue a track but never start one
        self.confirm_hits = confirm_hits  # a one-frame false alarm never gets an ID
        self.max_lost = round(max_lost_s * fps)
        self.max_log_ratio = math.log(max_size_ratio)
        self.tracks = []
        self._next_id = 1

    def update(self, detections, camera):
        """detections: TrackedBox list (ids ignored); camera: 2x3 affine, previous -> current frame.

        Returns the detections that belong to a confirmed track, with their IDs filled in.
        """
        detections = drop_duplicates(detections)
        for t in self.tracks:
            t.kf.warp(camera)
            t.kf.predict()
            t.lost += 1  # cleared below if this frame has a match

        out = []
        matches = self._match(detections)
        for t, i in matches:
            d = detections[i]
            t.kf.update(np.array(d.center))
            t.size += 0.5 * (d.size - t.size)
            t.hits += 1
            t.lost = 0
            if t.id is None and t.hits >= self.confirm_hits:
                t.id, self._next_id = self._next_id, self._next_id + 1
            if t.id is not None:
                out.append(TrackedBox(t.id, d.conf, d.box))

        # An unconfirmed track must be seen in every frame until it is confirmed.
        self.tracks = [t for t in self.tracks if t.lost <= (self.max_lost if t.id is not None else 0)]

        used = {i for _, i in matches}
        for i, d in enumerate(detections):
            if i not in used and d.conf >= self.new_conf:
                self.tracks.append(_Track(new_filter(d, self.q), d.size))
        return out

    def _match(self, detections):
        """Greedy nearest-first pairs. Enough here: scenes hold one or two well-separated drones."""
        pairs = []
        for t in self.tracks:
            gate = gate_radius(t.kf, t.size, self.frame_w)
            for i, d in enumerate(detections):
                resize = abs(math.log(d.size / t.size))
                dist = distance_to(t.kf, d)
                if resize <= self.max_log_ratio and dist <= gate:
                    # Tracks seen in the last frame choose first, then coasting ones, then unconfirmed
                    # ones. Otherwise a coasting duplicate and the live track take turns on one drone.
                    rank = 2 if t.id is None else int(t.lost > 1)
                    pairs.append((rank, dist / gate + 0.5 * resize, t, i))
        pairs.sort(key=lambda p: p[:2])
        matches, taken_t, taken_d = [], set(), set()
        for _, _, t, i in pairs:
            if id(t) not in taken_t and i not in taken_d:
                taken_t.add(id(t))
                taken_d.add(i)
                matches.append((t, i))
        return matches


class TargetFollower:
    """Picks the one drone to point at and keeps its filter, trail and forecast.

    A detection near the predicted position continues the same target even when the tracker gave it a
    new ID or none at all. Restarting the filter there would throw away the velocity estimate.
    """

    def __init__(self, fps, frame_w, q=1.0, trail=45, switch_after_s=0.2, coast_s=1.0):
        self.frame_w, self.q = frame_w, q
        self.switch_after = switch_after_s * fps  # how long to wait before giving up on a blinking target
        self.coast = coast_s * fps  # predicting longer than this without a sighting is guesswork
        self.trail = deque(maxlen=trail)
        self.id, self.kf, self.size = None, None, None
        self.lost = 0
        self.restarts = 0  # filter restarts, reported by the evaluation

    def update(self, boxes, camera):
        """Advance one frame. Returns the target's TrackedBox, or None if it was not seen."""
        if self.kf is not None:
            self.kf.warp(camera)
            self.kf.predict()
        if self.trail:
            moved = cv2.transform(np.array([self.trail], dtype=np.float32), camera)[0]
            self.trail = deque((tuple(p) for p in moved.tolist()), maxlen=self.trail.maxlen)
        hit = self._continue(boxes) or self._acquire(boxes)
        if hit is None:
            self.lost += 1
            if self.lost > self.coast:
                self.kf = None
            if self.lost > self.trail.maxlen:
                self.trail.clear()
            return None
        self.lost = 0
        self.size = hit.size
        self.trail.append(hit.center)
        return TrackedBox(self.id, hit.conf, hit.box)

    def cut_trail(self):
        """Forget where the target was in an earlier shot; keep where it is now, if it was just seen."""
        now = [self.trail[-1]] if self.trail and self.lost == 0 else []
        self.trail = deque(now, maxlen=self.trail.maxlen)

    @property
    def expected(self):
        """Where the target should be now, or None once coasting has gone on too long."""
        return None if self.kf is None else tuple(self.kf.x[:2])

    def forecast(self, steps, min_updates=5):
        if self.kf is None or self.kf.updates < min_updates:
            return None
        return self.kf.forecast(steps)

    def _continue(self, boxes):
        if self.kf is None:
            return None
        gate = gate_radius(self.kf, self.size, self.frame_w)
        near = [b for b in boxes if distance_to(self.kf, b) <= gate]
        if not near:
            return None
        hit = min(near, key=lambda b: (b.id != self.id, distance_to(self.kf, b)))
        self.kf.update(np.array(hit.center))
        self.id = hit.id if hit.id is not None else self.id
        return hit

    def _acquire(self, boxes):
        """Start on a new target, but only one the tracker has confirmed."""
        known = [b for b in boxes if b.id is not None]
        if not known or (self.kf is not None and self.lost < self.switch_after):
            return None
        hit = max(known, key=lambda b: b.conf)
        self.id, self.kf = hit.id, new_filter(hit, self.q)
        self.trail.clear()
        self.restarts += 1
        return hit


def new_filter(box, q):
    kf = KalmanCV(q=q, r=MEASUREMENT_NOISE_PX)
    kf.init(np.array(box.center))
    return kf


def boxes_from(result):
    """Ultralytics boxes -> TrackedBox list."""
    b = result.boxes
    ids = b.id.int().tolist() if b.id is not None else [None] * len(b)
    return [TrackedBox(i, c, tuple(xy)) for i, c, xy in zip(ids, b.conf.tolist(), b.xyxy.tolist())]


def detect(model, source, tracker, conf):
    """Yield the Ultralytics result for every frame of `source`, a video path or an iterable of images."""
    if tracker == DISTANCE:
        run, options = model.predict, {}
    else:
        run, options = model.track, {"tracker": tracker, "persist": True}
    options.update(conf=conf, stream=True, verbose=False)
    if isinstance(source, str):
        yield from run(source=source, **options)
    else:
        for frame in source:
            yield from run(source=frame, **options)


def track_frames(model, source, tracker, conf, fps, q=1.0):
    """Yield (frame, TrackedBox list, camera affine) for every frame of `source` (see detect).

    tracker: "distance", or the path of an Ultralytics tracker YAML.
    """
    camera, distance = CameraMotion(), None
    results = detect(model, source, tracker, conf)
    for r in results:
        A = camera(r.orig_img)
        boxes = boxes_from(r)
        if tracker == DISTANCE:
            if distance is None:
                distance = DistanceTracker(fps, r.orig_shape[1], q=q)
            boxes = distance.update(boxes, A)
        yield r.orig_img, boxes, A
