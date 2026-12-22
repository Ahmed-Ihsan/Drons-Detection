"""Helpers for running track_hud.py on a live camera as well as on video files.

Kept apart from track_hud.py so they can be tested without a camera, PyTorch or Ultralytics.
"""

import csv
import time
from datetime import datetime
from pathlib import Path

POINTING_HEADER = ["frame", "track_id", "conf", "cx", "cy", "pan_deg", "tilt_deg"]
STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://", "tcp://", "udp://")
DEFAULT_FPS = 30.0


def parse_source(source):
    """A camera number ("0") becomes an int, as OpenCV and Ultralytics expect; anything else is kept."""
    s = str(source).strip()
    return int(s) if s.isdigit() else s


def is_live(source):
    """True for a camera number or a network stream, which have no end and no fixed length."""
    source = parse_source(source)
    return isinstance(source, int) or source.lower().startswith(STREAM_PREFIXES)


def source_name(source):
    """Short label for the display and for file names."""
    source = parse_source(source)
    if isinstance(source, int):
        return f"camera {source}"
    if is_live(source):
        return source.split("://", 1)[1].split("/", 1)[0] or "stream"
    return Path(source).name


def output_stem(source, now=None):
    """File-name stem for the results.

    A video keeps its own name, as before. A live recording gets the date and time, so two recordings
    never overwrite each other: camera 0 started at 14:03:07 on 22 Dec 2026 -> live_cam0_20261222-140307.
    """
    source = parse_source(source)
    if not is_live(source):
        return Path(source).stem
    tag = f"cam{source}" if isinstance(source, int) else "stream"
    return f"live_{tag}_{(now or datetime.now()):%Y%m%d-%H%M%S}"


def measure_fps(cap, frames=30, max_seconds=5.0, clock=time.perf_counter):
    """Frame rate a capture really delivers, from the time between frames.

    Webcams often report a nominal rate (or 0) through CAP_PROP_FPS, and deliver fewer frames in poor light.
    Returns None if no two frames arrived.
    """
    stamps, start = [], clock()
    while len(stamps) < frames + 1 and clock() - start < max_seconds:
        ok, _ = cap.read()
        if not ok:
            break
        stamps.append(clock())
    if len(stamps) < 2:
        return None
    # The first read can include the camera warming up, so time from the first delivered frame.
    return (len(stamps) - 1) / (stamps[-1] - stamps[0])


def choose_fps(source, fps_arg, opener, measure=measure_fps):
    """The frame rate the tracker and forecast assume. Returns (fps, how it was found).

    --fps wins. A file reports its own rate. A live source is measured, because its reported rate is
    often wrong; if that fails the reported rate is used, then DEFAULT_FPS.
    opener(source) must return something with read(), get(prop) and release(), like cv2.VideoCapture.
    """
    if fps_arg:
        return float(fps_arg), "set with --fps"
    import cv2  # only here, so the rest of the module imports without OpenCV

    cap = opener(parse_source(source))
    try:
        reported = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if is_live(source):
            measured = measure(cap)
            if measured:
                return measured, "measured"
        if reported > 0:
            return float(reported), "reported by the source"
        return DEFAULT_FPS, "default, the source reported none"
    finally:
        cap.release()


class RateMeter:
    """Smoothed frames per second and processing delay per frame, for the live readout."""

    def __init__(self, smoothing=0.1, clock=time.perf_counter):
        self.smoothing, self.clock = smoothing, clock
        self.fps = None  # frames actually processed per second
        self.delay = None  # seconds from asking for a frame to having drawn it
        self._last = None
        self.frames = 0

    def tick(self, delay):
        """Call once per frame with that frame's processing time in seconds."""
        now = self.clock()
        if self._last is not None and now > self._last:
            rate = 1.0 / (now - self._last)
            self.fps = rate if self.fps is None else self.fps + self.smoothing * (rate - self.fps)
        self.delay = delay if self.delay is None else self.delay + self.smoothing * (delay - self.delay)
        self._last = now
        self.frames += 1

    def text(self):
        if self.fps is None:
            return "measuring"
        return f"{self.fps:.1f} fps, {1000 * self.delay:.0f} ms/frame"


class PointingLog:
    """Pointing CSV written row by row and flushed, so nothing is lost when a live run is stopped.

    Has append(), like the list track_hud.run() fills for a video, and counts frames as it goes.
    """

    def __init__(self, path, flush_every=1):
        self.path = Path(path)
        self._f = open(self.path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(POINTING_HEADER)
        self._f.flush()
        self.flush_every = max(1, flush_every)
        self.frames = self.tracked = 0

    def append(self, row):
        self._w.writerow(row)
        self.frames += 1
        self.tracked += row[1] != ""
        if self.frames % self.flush_every == 0:
            self._f.flush()

    def __len__(self):
        return self.frames

    def close(self):
        if not self._f.closed:
            self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
