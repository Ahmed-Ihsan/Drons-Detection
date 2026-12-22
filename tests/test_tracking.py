import unittest

import numpy as np

from tracking import DistanceTracker, TargetFollower, TrackedBox

STILL = np.array([[1.0, 0, 0], [0, 1.0, 0]])
FPS, W = 30, 640


def box(x, y, size=10, conf=0.6, id=None):
    return TrackedBox(id, conf, (x - size / 2, y - size / 2, x + size / 2, y + size / 2))


class DistanceTrackerTest(unittest.TestCase):
    def setUp(self):
        self.tracker = DistanceTracker(FPS, W)

    def feed(self, *frames, camera=STILL):
        return [self.tracker.update(list(f), camera) for f in frames]

    def test_keeps_one_id_when_boxes_never_overlap(self):
        # 15 px per frame with a 10 px box: consecutive boxes have zero overlap.
        out = self.feed(*[[box(50 + 15 * i, 200)] for i in range(30)])
        self.assertEqual({b.id for f in out[2:] for b in f}, {1})
        self.assertTrue(all(len(f) == 1 for f in out[2:]))

    def test_one_frame_false_alarm_gets_no_id(self):
        out = self.feed([box(100, 100)], [], [box(400, 300)], [], [])
        self.assertEqual(out, [[]] * 5)
        self.assertEqual(self.tracker.tracks, [])

    def test_weak_detection_continues_a_track_but_never_starts_one(self):
        self.assertEqual(self.feed(*[[box(100, 100, conf=0.2)]] * 5), [[]] * 5)
        self.feed(*[[box(100, 100)]] * 5)
        self.assertEqual(self.feed([box(101, 100, conf=0.12)])[0][0].id, 1)

    def test_same_id_after_a_gap_while_moving(self):
        self.feed(*[[box(100 + 5 * i, 100)] for i in range(20)])
        self.feed(*[[]] * 15)
        self.assertEqual(self.feed([box(100 + 5 * 35, 100)])[0][0].id, 1)

    def test_new_id_after_a_long_loss(self):
        self.feed(*[[box(100, 100)]] * 10, *[[]] * 61)
        self.assertEqual(self.feed(*[[box(100, 100)]] * 3)[-1][0].id, 2)

    def test_a_jump_across_the_frame_is_another_track(self):
        self.feed(*[[box(100, 100)]] * 10)
        self.assertEqual(self.feed(*[[box(500, 300)]] * 3)[-1][0].id, 2)

    def test_two_crossing_drones_keep_their_ids(self):
        frames = [[box(100 + 8 * i, 200), box(500 - 8 * i, 215)] for i in range(45)]
        out = self.feed(*frames)
        first, last = ({b.id: b.center[0] for b in f} for f in (out[5], out[-1]))
        self.assertEqual({i: x > 300 for i, x in first.items()}, {i: x < 300 for i, x in last.items()})

    def test_camera_motion_is_removed(self):
        self.feed(*[[box(300, 200)]] * 10)
        shift = np.array([[1.0, 0, 80], [0, 1.0, 0]])
        self.assertEqual(self.feed([box(380, 200)], camera=shift)[0][0].id, 1)

    def test_coasting_duplicate_does_not_take_turns_with_the_live_track(self):
        self.feed(*[[box(100, 100)]] * 10)  # ID 1, then it hops too far for its gate and becomes ID 2
        self.feed(*[[box(170, 100)]] * 3)
        out = self.feed(*[[box(170 - 6 * i, 100)] for i in range(20)])
        self.assertEqual({b.id for f in out for b in f}, {2})

    def test_two_boxes_on_one_drone_make_one_track(self):
        out = self.feed(*[[box(100, 100, conf=0.5), box(103, 101, size=12, conf=0.6)]] * 5)
        self.assertEqual([[b.id for b in f] for f in out[2:]], [[1]] * 3)
        self.assertEqual(len(self.tracker.tracks), 1)

    def test_confirmed_track_wins_over_a_new_one(self):
        self.feed(*[[box(100, 100)]] * 10)
        self.feed([box(100, 100), box(125, 100)])
        self.assertEqual(self.feed([box(112, 100)])[0][0].id, 1)


class TargetFollowerTest(unittest.TestCase):
    def setUp(self):
        self.f = TargetFollower(FPS, W)

    def follow(self, n=20, id=7, step=4):
        for i in range(n):
            self.f.update([box(100 + step * i, 100, id=id)], STILL)
        return 100 + step * n  # where it will be next

    def test_detection_without_an_id_does_not_restart_the_filter(self):
        x = self.follow()
        speed = self.f.kf.x[2]
        hit = self.f.update([box(x, 100, id=None)], STILL)
        self.assertEqual((hit.id, self.f.restarts), (7, 1))
        self.assertAlmostEqual(self.f.kf.x[2], speed, delta=0.2)
        self.assertEqual(self.f.update([box(x + 4, 100, id=7)], STILL).id, 7)
        self.assertEqual(self.f.restarts, 1)

    def test_new_id_at_the_same_place_keeps_the_filter(self):
        x = self.follow()
        self.assertEqual(self.f.update([box(x, 100, id=9)], STILL).id, 9)
        self.assertEqual(self.f.restarts, 1)

    def test_detection_without_an_id_is_never_a_new_target(self):
        self.assertIsNone(self.f.update([box(100, 100, id=None)], STILL))

    def test_does_not_jump_to_another_object_when_the_target_blinks(self):
        x = self.follow()
        self.assertIsNone(self.f.update([box(500, 400, conf=0.9, id=8)], STILL))
        self.assertEqual(self.f.update([box(x + 4, 100, id=7)], STILL).id, 7)

    def test_switches_when_the_target_stays_gone(self):
        self.follow()
        hits = [self.f.update([box(500, 400, id=8)], STILL) for _ in range(10)]
        self.assertEqual((hits[-1].id, self.f.restarts, len(self.f.trail)), (8, 2, 4))

    def test_gives_up_coasting_after_a_second(self):
        self.follow()
        for _ in range(FPS):
            self.f.update([], STILL)
        self.assertIsNotNone(self.f.expected)
        self.f.update([], STILL)
        self.assertIsNone(self.f.expected)
        self.assertIsNone(self.f.forecast(30))

    def test_trail_and_forecast_follow_the_camera(self):
        self.follow(step=0)
        self.f.update([box(150, 100, id=7)], np.array([[1.0, 0, 50], [0, 1.0, 0]]))
        np.testing.assert_allclose(np.array(self.f.trail)[:, 0], 150, atol=1e-3)
        self.assertEqual(len(self.f.trail), 21)
        self.assertAlmostEqual(self.f.forecast(30)[-1][0][0], 150, delta=1)


if __name__ == "__main__":
    unittest.main()
