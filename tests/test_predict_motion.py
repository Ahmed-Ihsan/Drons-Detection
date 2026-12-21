import numpy as np
import pytest

from predict_motion import CameraMotion, Hold, KalmanCA, KalmanCV


def feed(kf, points):
    kf.init(np.array(points[0], float))
    for p in points[1:]:
        kf.predict()
        kf.update(np.array(p, float))
    return kf


def test_kalman_cv_learns_constant_velocity():
    kf = feed(KalmanCV(q=1.0, r=2.0), [(10 * i, 100) for i in range(15)])
    kf.predict()
    assert kf.x[0] == pytest.approx(150, abs=3)
    assert kf.x[2] == pytest.approx(10, abs=1)  # vx, px/frame
    assert kf.x[3] == pytest.approx(0, abs=1)


def test_kalman_forecast_positions_and_covariance_growth():
    kf = feed(KalmanCV(q=1.0, r=2.0), [(10 * i, 50) for i in range(15)])
    fc = kf.forecast(10)
    assert len(fc) == 10
    xs = [pos[0] for pos, _ in fc]
    assert xs == sorted(xs)  # keeps moving right
    assert fc[-1][0][0] == pytest.approx(240, abs=15)
    # Uncertainty grows with horizon.
    assert np.trace(fc[-1][1]) > np.trace(fc[0][1])


def test_kalman_ca_forecasts_acceleration():
    pts = [(i * i, 0) for i in range(15)]  # x = t^2, accelerating
    kf = feed(KalmanCA(q=0.5, r=2.0), pts)
    fc = kf.forecast(5)
    # True continuation at t=19 is 361; CA should get much closer than holding.
    assert fc[-1][0][0] == pytest.approx(361, abs=60)
    assert fc[-1][0][0] > pts[-1][0] + 80


def test_kalman_update_pulls_toward_measurement():
    kf = KalmanCV(q=0.1, r=2.0)
    kf.init(np.array([0.0, 0.0]))
    kf.predict()
    kf.update(np.array([10.0, 0.0]))
    assert 0 < kf.x[0] < 10


def test_kalman_warp_translates_state():
    kf = feed(KalmanCV(q=1.0, r=2.0), [(10 * i, 100) for i in range(10)])
    before = kf.x.copy()
    A = np.array([[1.0, 0, 5], [0, 1.0, -3]])  # camera shifted the scene by (+5, -3)
    kf.warp(A)
    assert kf.x[0] == pytest.approx(before[0] + 5)
    assert kf.x[1] == pytest.approx(before[1] - 3)
    assert kf.x[2] == pytest.approx(before[2])  # velocity unchanged by translation


def test_hold_baseline():
    h = Hold()
    h.init(np.array([7.0, 8.0]))
    h.predict()
    assert h.forecast(3)[-1][0].tolist() == [7.0, 8.0]
    h.warp(np.array([[1.0, 0, 1], [0, 1.0, 2]]))
    assert h.x.tolist() == [8.0, 10.0]


def synthetic_frame(shift_x=0, shift_y=0, seed=0):
    rng = np.random.default_rng(seed)
    frame = np.zeros((240, 320, 3), np.uint8)
    pts = rng.integers(20, 300, size=(120, 2))
    for x, y in pts:
        frame[max(0, y + shift_y - 2):y + shift_y + 3, max(0, x + shift_x - 2):x + shift_x + 3] = 255
    return frame


def test_camera_motion_first_frame_is_identity():
    cm = CameraMotion()
    A = cm(synthetic_frame())
    assert A == pytest.approx(np.array([[1.0, 0, 0], [0, 1.0, 0]]))


def test_camera_motion_recovers_translation():
    cm = CameraMotion()
    cm(synthetic_frame(0, 0))
    A = cm(synthetic_frame(6, -4))
    assert A[0, 2] == pytest.approx(6, abs=2)
    assert A[1, 2] == pytest.approx(-4, abs=2)


def test_camera_motion_blank_frames_are_identity():
    cm = CameraMotion()
    blank = np.zeros((240, 320, 3), np.uint8)
    cm(blank)
    A = cm(blank)
    assert A == pytest.approx(np.array([[1.0, 0, 0], [0, 1.0, 0]]))
