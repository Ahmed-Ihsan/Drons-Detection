import unittest

from camera import Camera


class CameraTest(unittest.TestCase):
    cam = Camera(640, 480, 22.2)

    def test_edge_of_frame_is_half_the_field_of_view(self):
        self.assertAlmostEqual(self.cam.off_axis(640, 240)[0], 11.1)
        self.assertAlmostEqual(self.cam.radius(11.1), 320)

    def test_signs(self):
        pan, tilt = self.cam.off_axis(400, 100)
        self.assertGreater(pan, 0)
        self.assertGreater(tilt, 0)

    def test_centre_is_on_axis(self):
        self.assertEqual(self.cam.off_axis(320, 240), (0, 0))


if __name__ == "__main__":
    unittest.main()
