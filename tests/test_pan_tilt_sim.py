import math
import unittest

import numpy as np

from camera import Camera
from pan_tilt_sim import (MAX_RATE, Mount, angle_between, angles_of, direction, image_motion, project,
                          simulate, unproject)

CAM = Camera(640, 512, 22.2)


class MountTest(unittest.TestCase):
    def test_commands_are_clamped_to_the_angle_limits(self):
        m = Mount(delay=0.0)
        m.command(170.0, 95.0)
        m.advance(2.0)
        self.assertAlmostEqual(m.pan, 150.0)
        self.assertAlmostEqual(m.tilt, 80.0)
        m.command(-170.0, -30.0)
        m.advance(2.0)
        self.assertAlmostEqual(m.pan, -150.0)
        self.assertAlmostEqual(m.tilt, -10.0)

    def test_start_angles_are_clamped_too(self):
        m = Mount(200.0, -45.0)
        self.assertEqual((m.pan, m.tilt), (150.0, -10.0))

    def test_slew_rate_is_limited(self):
        m = Mount(delay=0.0)
        m.command(100.0, 0.0)
        m.advance(0.1)
        self.assertAlmostEqual(m.pan, MAX_RATE * 0.1, places=6)

    def test_nothing_moves_before_the_delay(self):
        m = Mount(delay=0.085)
        m.command(10.0, 5.0)
        m.advance(0.080, steps=80)
        self.assertEqual((m.pan, m.tilt), (0.0, 0.0))
        m.advance(0.010, steps=10)
        self.assertGreater(m.pan, 0.0)
        self.assertGreater(m.tilt, 0.0)

    def test_arrives_after_delay_plus_travel(self):
        m = Mount(delay=0.085)
        m.command(34.0, 0.0)  # 0.1 s of travel at 340 deg/s
        m.advance(0.2, steps=200)
        self.assertAlmostEqual(m.pan, 34.0, places=6)


class GeometryTest(unittest.TestCase):
    def test_angles_round_trip(self):
        for pan, tilt in [(0, 0), (30, 10), (-120, 45), (149, -9)]:
            p, t = angles_of(direction(pan, tilt))
            self.assertAlmostEqual(p, pan)
            self.assertAlmostEqual(t, tilt)

    def test_target_on_axis_is_at_the_image_centre(self):
        u, v = project(CAM, 40.0, 20.0, 50 * direction(40.0, 20.0))
        self.assertAlmostEqual(u, 320.0)
        self.assertAlmostEqual(v, 256.0)

    def test_matches_camera_off_axis_signs(self):
        # Right of and above the axis -> right of and above the centre, as camera.py defines.
        u, v = project(CAM, 0.0, 0.0, direction(5.0, 3.0))
        pan, tilt = CAM.off_axis(u, v)
        self.assertGreater(pan, 0)
        self.assertGreater(tilt, 0)
        self.assertAlmostEqual(pan, 5.0, places=1)

    def test_unproject_inverts_project(self):
        p = np.array([7.0, 40.0, 9.0])
        uv = project(CAM, 10.0, 12.0, p)
        self.assertLess(angle_between(unproject(CAM, 10.0, 12.0, *uv), p), 1e-6)

    def test_image_motion_follows_a_mount_turn(self):
        p = np.array([3.0, 60.0, 5.0])
        before, after = (2.0, 4.0), (3.3, 3.5)  # one frame at about 38 deg/s, the fastest crossing
        A = image_motion(CAM, before, after)
        u0, v0 = project(CAM, *before, p)
        predicted = A @ np.array([u0, v0, 1.0])
        actual = project(CAM, *after, p)
        self.assertLess(math.dist(predicted, actual), 0.5)  # an affine is close to the true homography


class SimulationTest(unittest.TestCase):
    def test_same_seed_same_result(self):
        a = simulate("circle", "forecast", seed=4, duration=2.0)
        b = simulate("circle", "forecast", seed=4, duration=2.0)
        np.testing.assert_array_equal(a.errors, b.errors)

    def test_forecast_cancels_most_of_the_lag_on_a_crossing(self):
        cur = simulate("straight", "current", seed=0, duration=4.0)
        fc = simulate("straight", "forecast", seed=0, duration=4.0)
        self.assertTrue(cur.visible.all() and fc.visible.all())
        self.assertLess(np.median(fc.errors), 0.5 * np.median(cur.errors))


if __name__ == "__main__":
    unittest.main()
