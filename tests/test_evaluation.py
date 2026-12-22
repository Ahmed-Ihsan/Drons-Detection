import unittest

import numpy as np

from evaluate_tracking import forecast_errors, id_changes, score_position
from label_videos import apply_label
from tracking import TrackedBox

STILL = np.array([[1.0, 0, 0], [0, 1.0, 0]])


def at(x, y, id=1):
    return TrackedBox(id, 0.5, (x - 5, y - 5, x + 5, y + 5))


def label(x, y):
    return {"box": [x - 5, y - 5, x + 5, y + 5]}


class ScoreTest(unittest.TestCase):
    def test_counts_each_outcome(self):
        hits = [at(100, 100), at(300, 100), None, at(50, 50), None]
        frames = {"0": label(103, 100), "1": label(100, 100), "2": label(100, 100), "3": {"box": None},
                  "4": {"box": None}}
        self.assertEqual(score_position(hits, frames), {"visible": 3, "on": 1, "wrong": 2, "missed": 1})

    def test_id_change_counts_only_inside_a_shot(self):
        hits = [at(0, 0, 1), None, at(0, 0, 2), at(0, 0, 3)]
        self.assertEqual(id_changes(hits, cuts=[]), 2)
        self.assertEqual(id_changes(hits, cuts=[1]), 1)

    def test_forecast_is_compared_with_the_later_label(self):
        # Moves 2 px per frame, and the forecast assumes exactly that.
        fc = [np.array([[2.0 * (t + s), 0] for s in range(1, 31)]) for t in range(61)]
        frames = {"60": label(120, 0)}
        errors = forecast_errors(fc, [STILL] * 61, frames, cuts=[], fps=30)
        self.assertEqual({h: len(e) for h, e in errors.items()}, {0.25: 1, 0.5: 1, 1.0: 1})
        self.assertAlmostEqual(max(max(e) for e in errors.values()), 0)
        errors = forecast_errors(fc, [STILL] * 61, frames, cuts=[50], fps=30)
        self.assertEqual({h: len(e) for h, e in errors.items()}, {0.25: 1, 0.5: 0, 1.0: 0})


class ApplyLabelTest(unittest.TestCase):
    def setUp(self):
        self.data = {"width": 640, "height": 512, "frames": {"0": {"box": [1, 1, 5, 5], "reviewed": False}}}

    def test_records_a_box_or_its_absence(self):
        apply_label(self.data, "0", [10, 10, 20.04, 20])
        self.assertEqual(self.data["frames"]["0"], {"box": [10, 10, 20.0, 20], "reviewed": True})
        apply_label(self.data, "0", None)
        self.assertIsNone(self.data["frames"]["0"]["box"])

    def test_rejects_bad_input(self):
        for frame, box in (("1", None), ("0", [5, 5, 1, 1]), ("0", [0, 0, 700, 10]), ("0", [1, 2, 3]), ("0", "x"),
                           ("0", [float("nan")] * 4)):
            with self.assertRaises(ValueError):
                apply_label(self.data, frame, box)
        self.assertFalse(self.data["frames"]["0"]["reviewed"])


if __name__ == "__main__":
    unittest.main()
