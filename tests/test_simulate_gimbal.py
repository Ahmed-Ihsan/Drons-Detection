import unittest

import numpy as np

from noor_tasks.simulate_gimbal import (CAMERA, DELAY, MAX_SPEED, PATHS, Mount, angles_to, direction, image_motion,
                                        project, score, simulate, unproject)

DT = 0.001


def run(mount, seconds, start=0.0):
    """Step the mount and return its pan at every step."""
    pans = []
    for i in range(1, round(seconds / DT) + 1):
        mount.step(start + i * DT, DT)
        pans.append(mount.pan)
    return np.array(pans)


class MountTest(unittest.TestCase):
    def test_stops_at_its_limits(self):
        for goal, end in (((170, 95), (150, 80)), ((-170, -30), (-150, -10))):
            mount = Mount(0, 0)
            mount.command(0, *goal)
            run(mount, 2)
            self.assertEqual(mount.pose, end)

    def test_does_not_start_outside_its_limits(self):
        self.assertEqual(Mount(200, -50).pose, (150, -10))

    def test_moves_only_after_the_delay(self):
        mount = Mount(0, 0)
        mount.command(0, 10, 0)
        pans = run(mount, 0.2)
        moving = np.flatnonzero(pans > 0)[0] + 1  # step number, 1 ms each
        self.assertEqual(moving, round(DELAY / DT))

    def test_never_faster_than_its_top_speed(self):
        mount = Mount(0, 0, delay=0)
        mount.command(0, 100, 0)
        pans = run(mount, 0.5)
        self.assertAlmostEqual(np.diff(pans).max() / DT, MAX_SPEED)
        self.assertAlmostEqual((np.flatnonzero(pans >= 100)[0] + 1) * DT, 100 / MAX_SPEED, delta=2 * DT)

    def test_commands_take_effect_in_order(self):
        mount = Mount(0, 0)
        mount.command(0, 10, 0)
        mount.command(0.1, -10, 0)
        self.assertEqual(run(mount, 0.18)[-1], 10)
        self.assertEqual(run(mount, 0.2, start=0.18)[-1], -10)


class GeometryTest(unittest.TestCase):
    def test_agrees_with_the_project_camera(self):
        u, _ = project(CAMERA, (0, 0), direction(5, 0))
        _, v = project(CAMERA, (0, 0), direction(0, 5))
        self.assertAlmostEqual(CAMERA.off_axis(u, 240)[0], 5)
        self.assertAlmostEqual(CAMERA.off_axis(320, v)[1], 5)

    def test_unproject_undoes_project(self):
        pose = (40, 30)
        np.testing.assert_allclose(unproject(CAMERA, pose, project(CAMERA, pose, direction(45, 27))), (45, 27))

    def test_behind_the_camera_is_not_in_the_picture(self):
        self.assertIsNone(project(CAMERA, (0, 0), direction(180, 0)))

    def test_image_motion_follows_a_fixed_point(self):
        before, after, point = (40, 30), (41, 29.5), direction(43, 32)
        moved = image_motion(CAMERA, before, after) @ np.append(project(CAMERA, before, point), 1)
        np.testing.assert_allclose(moved, project(CAMERA, after, point), atol=1)


class SimulationTest(unittest.TestCase):
    def test_same_seed_same_result(self):
        np.testing.assert_array_equal(simulate("random", "forecast", 3), simulate("random", "forecast", 3))

    def test_drone_really_moves_as_described(self):
        t = np.arange(0, 10, 0.01)
        speed = {name: np.linalg.norm(np.diff(path(t, np.random.default_rng(0)), axis=0), axis=1) / 0.01
                 for name, path in PATHS.items()}
        self.assertLess(speed["hover"].max(), 1)
        self.assertAlmostEqual(speed["straight"].max(), 20)
        self.assertAlmostEqual(speed["circle"].mean(), 12, delta=0.1)
        self.assertAlmostEqual(speed["turn"][0], 15)
        x = PATHS["turn"](t, None)[:, 0]
        self.assertTrue(x[499] > x[0] and x[-1] < x[530])  # it goes out and comes back

    def test_error_is_the_lag_when_aiming_at_the_current_position(self):
        # Closest at 5 s, crossing at 20 m/s. The mount works on a picture between DELAY and DELAY + one frame old.
        log = simulate("straight", "current", 0)
        near = log[np.abs(log[:, 0] - 5) < 0.1, 1]
        rate = np.degrees(20 / np.hypot(30, 10))
        self.assertAlmostEqual(near.mean(), rate * (DELAY + 0.5 / 30), delta=0.3)

    def test_without_delay_a_still_target_is_hit(self):
        self.assertLess(score([simulate("hover", "current", 0, delay=0)])["rms_deg"], 0.05)

    def test_angles(self):
        np.testing.assert_allclose(angles_to(direction(-70, 25)), (-70, 25))


if __name__ == "__main__":
    unittest.main()
