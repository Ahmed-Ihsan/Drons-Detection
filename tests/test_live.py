import csv
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from live import (POINTING_HEADER, PointingLog, RateMeter, choose_fps, is_live, measure_fps, output_stem,
                  parse_source, source_name)


class FakeClock:
    """Advances by `step` on every call."""

    def __init__(self, step):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


class FrameClock:
    """Advances only when a frame arrives, like a camera delivering at a fixed rate."""

    def __init__(self, fps):
        self.t, self.period = 0.0, 1 / fps

    def __call__(self):
        return self.t


class FakeCapture:
    """Stands in for cv2.VideoCapture: `frames` successful reads, then failures."""

    def __init__(self, reported_fps=0.0, frames=1000, clock=None):
        self.reported, self.left, self.released, self.clock = reported_fps, frames, False, clock

    def read(self):
        self.left -= 1
        if self.clock is not None:
            self.clock.t += self.clock.period
        return self.left >= 0, None

    def get(self, prop):
        return self.reported

    def release(self):
        self.released = True


class SourceTest(unittest.TestCase):
    def test_camera_number_becomes_an_int(self):
        self.assertEqual(parse_source("0"), 0)
        self.assertEqual(parse_source(" 2 "), 2)
        self.assertEqual(parse_source("videos/drone.mp4"), "videos/drone.mp4")

    def test_live_sources(self):
        self.assertTrue(is_live("0"))
        self.assertTrue(is_live(1))
        self.assertTrue(is_live("rtsp://192.168.1.10/stream"))
        self.assertFalse(is_live("videos/drone_short_1.mp4"))
        self.assertFalse(is_live("clips/0.mp4"))

    def test_names(self):
        self.assertEqual(source_name("0"), "camera 0")
        self.assertEqual(source_name("rtsp://192.168.1.10:554/live"), "192.168.1.10:554")
        self.assertEqual(source_name("videos/drone_short_1.mp4"), "drone_short_1.mp4")


class OutputStemTest(unittest.TestCase):
    def test_video_keeps_its_name(self):
        self.assertEqual(output_stem("videos/drone_short_1.mp4"), "drone_short_1")

    def test_live_recordings_are_dated(self):
        when = datetime(2026, 12, 22, 14, 3, 7)
        self.assertEqual(output_stem("0", when), "live_cam0_20261222-140307")
        self.assertEqual(output_stem("rtsp://cam/x", when), "live_stream_20261222-140307")

    def test_live_recordings_a_second_apart_differ(self):
        a = output_stem(0, datetime(2026, 12, 22, 14, 3, 7))
        b = output_stem(0, datetime(2026, 12, 22, 14, 3, 8))
        self.assertNotEqual(a, b)


class FrameRateTest(unittest.TestCase):
    def test_measures_the_delivered_rate(self):
        clock = FrameClock(25)
        fps = measure_fps(FakeCapture(clock=clock), frames=20, clock=clock)
        self.assertAlmostEqual(fps, 25.0, places=6)

    def test_no_frames_gives_none(self):
        self.assertIsNone(measure_fps(FakeCapture(frames=0), clock=FakeClock(0.01)))

    def test_one_frame_is_not_enough(self):
        self.assertIsNone(measure_fps(FakeCapture(frames=1), max_seconds=1.0, clock=FakeClock(0.1)))

    def test_fps_option_wins(self):
        opened = []
        fps, how = choose_fps("0", 12.5, lambda s: opened.append(s) or FakeCapture(30))
        self.assertEqual((fps, opened), (12.5, []))
        self.assertIn("--fps", how)

    def test_file_uses_its_own_rate(self):
        cap = FakeCapture(reported_fps=24.0)
        fps, _ = choose_fps("videos/x.mp4", None, lambda s: cap, measure=lambda c: self.fail("measured a file"))
        self.assertEqual(fps, 24.0)
        self.assertTrue(cap.released)

    def test_camera_is_measured_not_trusted(self):
        fps, how = choose_fps("0", None, lambda s: FakeCapture(reported_fps=30.0), measure=lambda c: 14.7)
        self.assertEqual((fps, how), (14.7, "measured"))

    def test_falls_back_when_nothing_is_known(self):
        fps, _ = choose_fps("0", None, lambda s: FakeCapture(reported_fps=0.0), measure=lambda c: None)
        self.assertEqual(fps, 30.0)

    def test_camera_number_is_opened_as_an_int(self):
        opened = []
        choose_fps("1", None, lambda s: opened.append(s) or FakeCapture(30), measure=lambda c: 30)
        self.assertEqual(opened, [1])


class RateMeterTest(unittest.TestCase):
    def test_settles_on_the_frame_rate_and_delay(self):
        meter = RateMeter(smoothing=0.5, clock=FakeClock(0.05))
        self.assertEqual(meter.text(), "measuring")
        for _ in range(30):
            meter.tick(0.04)
        self.assertAlmostEqual(meter.fps, 20.0, places=3)
        self.assertAlmostEqual(meter.delay, 0.04, places=6)
        self.assertEqual(meter.text(), "20.0 fps, 40 ms/frame")


class PointingLogTest(unittest.TestCase):
    def test_rows_are_on_disk_before_close(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "live.csv"
            log = PointingLog(path)
            log.append([0, 1, "0.900", "10.00", "20.00", "1.000", "-2.000"])
            log.append([1, "", "", "", "", "", ""])
            with open(path, newline="") as f:  # read while the log is still open, as after a crash
                rows = list(csv.reader(f))
            log.close()
        self.assertEqual(rows[0], POINTING_HEADER)
        self.assertEqual(len(rows), 3)
        self.assertEqual((log.frames, log.tracked, len(log)), (2, 1, 2))


if __name__ == "__main__":
    unittest.main()
