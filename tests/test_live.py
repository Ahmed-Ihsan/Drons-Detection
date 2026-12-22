import csv
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np

from live import CSV_HEADER, WARMUP_FRAMES, CameraError, CsvRows, LiveCamera, Rate, camera_index, recording_name


class FakeCapture:
    """A camera whose clock advances one period per frame."""

    def __init__(self, frames, fps=20.0, opened=True):
        self.left, self.period, self.opened, self.now, self.released = frames, 1 / fps, opened, 0.0, False

    def set(self, *_):
        pass

    def isOpened(self):
        return self.opened

    def read(self):
        self.now += self.period
        if self.left <= 0:
            return False, None
        self.left -= 1
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        self.released = True


def camera(cap, **kw):
    return LiveCamera(0, open_capture=lambda _: cap, clock=lambda: cap.now, **kw)


class SourceTest(unittest.TestCase):
    def test_a_number_is_a_camera_and_anything_else_a_file(self):
        self.assertEqual([camera_index(s) for s in ("0", "12", "videos/drone.mp4", "0.mp4")], [0, 12, None, None])

    def test_recordings_are_named_by_time(self):
        self.assertEqual(recording_name(datetime(2026, 12, 23, 9, 5, 7)), "live_20261223_090507")


class LiveCameraTest(unittest.TestCase):
    def test_a_missing_camera_is_reported(self):
        for cap in (FakeCapture(0, opened=False), FakeCapture(0)):  # not there, or there but dark
            with self.assertRaises(CameraError):
                camera(cap)
            self.assertTrue(cap.released)

    def test_ends_when_the_camera_stops(self):
        self.assertEqual(len(list(camera(FakeCapture(8)))), 7)  # one frame is used to check the camera

    def test_time_limit(self):
        self.assertAlmostEqual(len(list(camera(FakeCapture(10_000, fps=20), seconds=30))), 600, delta=1)

    def test_measures_the_rate_of_the_whole_loop(self):
        cap = FakeCapture(1000, fps=20)

        def slow(_):
            cap.now += 0.05  # processing takes as long as a frame, so only 10 per second get through

        self.assertAlmostEqual(camera(cap).measure_fps(slow), 10)

    def test_a_camera_that_dies_while_measuring_is_reported(self):
        with self.assertRaises(CameraError):
            camera(FakeCapture(WARMUP_FRAMES)).measure_fps(lambda _: None)


class RateTest(unittest.TestCase):
    def test_nothing_measured_yet(self):
        rate = Rate()
        self.assertEqual((rate.fps, rate.average_fps, rate.delay_ms), (None, None, None))

    def test_recent_and_average_rate_and_delay(self):
        rate, t = Rate(window=5), 0.0
        for period, n in ((0.1, 10), (0.05, 10)):
            for _ in range(n):
                rate.update(t, t + period / 2)
                t += period
        self.assertAlmostEqual(rate.fps, 20)
        self.assertAlmostEqual(rate.delay_ms, 25)
        self.assertAlmostEqual(rate.average_fps, 19 / (10 * 0.1 + 9 * 0.05))
        self.assertAlmostEqual(rate.average_delay_ms, 37.5)


class CsvRowsTest(unittest.TestCase):
    def test_every_row_is_on_disk_before_the_run_ends(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "live.csv"
            rows = CsvRows(path)
            rows.append([0, 3, "0.9", 1, 2, 3, 4])
            rows.append([1, "", "", "", "", "", ""])
            with open(path) as f:  # not closed yet, as after a crash
                saved = list(csv.reader(f))
            rows.close()
        self.assertEqual(saved, [CSV_HEADER, ["0", "3", "0.9", "1", "2", "3", "4"], ["1"] + [""] * 6])
        self.assertEqual((rows.count, rows.tracked), (2, 1))


if __name__ == "__main__":
    unittest.main()
