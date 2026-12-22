import unittest

import numpy as np

from cuts import SceneCuts
from tracking import TargetFollower, TrackedBox

STILL = np.array([[1.0, 0, 0], [0, 1.0, 0]])


def image(level):
    return np.full((48, 64, 3), level, np.uint8)


def cuts_in(shots):
    """shots: (grey level, drone position) per frame."""
    cuts = SceneCuts()
    found = [cuts.update(image(level), position) for level, position in shots]
    return cuts.frames, [i for i, f in enumerate(found) if f]


class SceneCutsTest(unittest.TestCase):
    def test_a_new_picture_is_a_cut(self):
        self.assertEqual(cuts_in([(100, None)] * 5 + [(150, None)] * 5), ([5], [5]))

    def test_a_hop_with_a_small_image_change_is_a_cut(self):
        self.assertEqual(cuts_in([(100, (50, 50))] * 5 + [(102, (300, 50))] * 5), ([5], [5]))

    def test_the_cut_is_dated_to_the_image_change_when_the_drone_reappears_later(self):
        shots = [(100, (50, 50))] * 5 + [(102, None)] * 4 + [(102, (300, 50))]
        self.assertEqual(cuts_in(shots), ([5], [5, 9]))  # suspected at 5, certain at 9

    def test_neither_sign_alone_is_a_cut(self):
        self.assertEqual(cuts_in([(100, (50, 50))] * 5 + [(100, (300, 50))] * 5), ([], []))  # another drone
        self.assertEqual(cuts_in([(100, (50, 50))] * 5 + [(102, (52, 50))] * 5), ([], []))  # a video keyframe

    def test_a_missed_detection_at_a_keyframe_is_not_listed_as_a_cut(self):
        shots = [(100, (50, 50))] * 5 + [(102, None)] + [(102, (54, 50))] * 3
        self.assertEqual(cuts_in(shots), ([], [5]))

    def test_a_hop_after_a_long_absence_is_not_a_cut(self):
        self.assertEqual(cuts_in([(100, (50, 50))] + [(102, None)] * 30 + [(102, (300, 50))]), ([], [1]))


class CutTrailTest(unittest.TestCase):
    def follower(self, n=10):
        f = TargetFollower(30, 640)
        for i in range(n):
            f.update([TrackedBox(1, 0.6, (95 + i, 95, 105 + i, 105))], STILL)
        return f

    def test_keeps_only_the_new_position(self):
        f = self.follower()
        f.cut_trail()
        self.assertEqual(list(f.trail), [(109, 100)])
        self.assertEqual(f.trail.maxlen, 45)

    def test_keeps_nothing_while_the_target_is_lost(self):
        f = self.follower()
        f.update([], STILL)
        f.cut_trail()
        self.assertEqual(len(f.trail), 0)


if __name__ == "__main__":
    unittest.main()
