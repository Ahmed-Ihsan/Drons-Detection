"""The parts of track_hud.py that a live camera needs and a video file does not.

LiveCamera   frames from a numbered camera, with a time limit
Rate         measured frame rate and delay per frame
CsvRows      pointing rows written to disk one by one, so stopping at any moment keeps them
"""

import csv
import time
from collections import deque

import cv2

CSV_HEADER = ["frame", "track_id", "conf", "cx", "cy", "pan_deg", "tilt_deg"]
START_TIMEOUT_S = 5.0  # a webcam may need a moment before its first frame
WARMUP_FRAMES, SETTLE_FRAMES = 25, 5  # the first few are slow while the model loads


class CameraError(RuntimeError):
    pass


def camera_index(source):
    """The camera number in --source, or None when it names a file."""
    return int(source) if source.isdecimal() else None


def recording_name(now):
    return f"live_{now:%Y%m%d_%H%M%S}"


class LiveCamera:
    """Iterate over the frames of a camera until it stops, or until `seconds` have passed."""

    def __init__(self, index, seconds=None, open_capture=cv2.VideoCapture, clock=time.perf_counter):
        self.seconds, self.clock = seconds, clock
        self.captured = None  # when the newest frame arrived
        self.cap = open_capture(index)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # prefer the newest frame to a queue of old ones
        start = clock()
        while not (self.cap.isOpened() and self.cap.read()[0]):
            if not self.cap.isOpened() or clock() - start > START_TIMEOUT_S:
                self.close()
                raise CameraError(f"camera {index} gives no picture. Check that it is connected and not in use. On "
                                  "macOS also allow it for Terminal in System Settings > Privacy & Security > Camera")

    def read(self):
        ok, frame = self.cap.read()
        self.captured = self.clock()
        return frame if ok else None

    def __iter__(self):
        start = self.clock()
        while self.seconds is None or self.clock() - start < self.seconds:
            frame = self.read()
            if frame is None:
                return
            yield frame

    def measure_fps(self, process):
        """Frames per second when each one goes through `process`, which is usually slower than the camera."""
        times = []
        for _ in range(WARMUP_FRAMES):
            frame = self.read()
            if frame is None:
                raise CameraError("the camera stopped while its frame rate was being measured")
            process(frame)
            times.append(self.clock())
        times = times[SETTLE_FRAMES:]
        return (len(times) - 1) / (times[-1] - times[0])

    def close(self):
        self.cap.release()


class Rate:
    """Frame rate over the last `window` frames, and how old each frame was when its aim was ready."""

    def __init__(self, window=30):
        self.times, self.delays = deque(maxlen=window), deque(maxlen=window)
        self.first = self.last = None
        self.frames, self.total_delay = 0, 0.0

    def update(self, captured, ready):
        self.times.append(captured)
        self.delays.append(ready - captured)
        self.first = captured if self.first is None else self.first
        self.last = captured
        self.frames += 1
        self.total_delay += ready - captured

    @property
    def fps(self):
        """Recent rate, or None until two frames have arrived."""
        return (len(self.times) - 1) / (self.times[-1] - self.times[0]) if len(self.times) > 1 else None

    @property
    def average_fps(self):
        return (self.frames - 1) / (self.last - self.first) if self.frames > 1 else None

    @property
    def delay_ms(self):
        return 1000 * sum(self.delays) / len(self.delays) if self.delays else None

    @property
    def average_delay_ms(self):
        return 1000 * self.total_delay / self.frames if self.frames else None

    @property
    def elapsed(self):
        return 0.0 if self.first is None else self.last - self.first


class CsvRows:
    """Takes rows like a list does, but keeps none of them in memory."""

    def __init__(self, path):
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.count = self.tracked = 0
        self._write(CSV_HEADER)

    def append(self, row):
        self._write(row)
        self.count += 1
        self.tracked += row[1] != ""

    def _write(self, row):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()
