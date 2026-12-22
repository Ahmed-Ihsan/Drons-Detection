"""Pan/tilt simulator: test the see, track, forecast, aim loop without the CVR-001 gimbal.

A simulated drone flies a known path. A virtual camera on a pan/tilt mount sees it, simulated detections
(with noise and missed frames) go through the real DistanceTracker and TargetFollower, and the mount is
told where to point. Because the drone's true position is known, the pointing error is exact.

Two ways of aiming are compared:
  current   point at where the drone was seen in the latest frame
  forecast  point at where the Kalman filter expects it once the mount's delay has passed

    python pan_tilt_sim.py                 # every path, fixed seed, prints a table
    python pan_tilt_sim.py --seed 3 --paths circle turn

Writes results/sim_aiming.csv and results/sim_aim_error.png. Needs only NumPy and OpenCV.

Coordinates: the mount sits at the origin, x east, y north (pan 0, tilt 0 looks north), z up. Pan is
positive to the right (towards east) and tilt positive upwards, as in camera.py. Angles are degrees.
"""

import argparse
import csv
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from camera import Camera
from tracking import DistanceTracker, TargetFollower, TrackedBox

HERE = Path(__file__).parent

# From docs/gimbal_design.html (CVR-001 rev A). The delay is an estimate until measured on the rig.
FPS = 30.0
WIDTH, HEIGHT = 640, 512  # inference size of the sample videos
HFOV = 22.2  # IMX477 behind a 16 mm lens
PAN_LIMITS = (-150.0, 150.0)
TILT_LIMITS = (-10.0, 80.0)
MAX_RATE = 340.0  # deg/s, XL430 no-load speed at 11.1 V
DELAY_S = 0.085  # photons to servo motion, about 80-90 ms

# From nots.md: measured on the real detector.
DETECTION_NOISE_PX = 0.3  # box-centre noise for drones smaller than 20 px
MISS_RATE = 0.015  # frames with no detection
DRONE_SPAN_M = 0.35
MIN_BOX_PX = 4.0

PHYSICS_STEPS = 32  # mount sub-steps per frame, so the delay and slew limit resolve to about 1 ms


# --- geometry -------------------------------------------------------------------------------------

def direction(pan, tilt):
    """Unit vector the mount points along."""
    p, t = math.radians(pan), math.radians(tilt)
    return np.array([math.cos(t) * math.sin(p), math.cos(t) * math.cos(p), math.sin(t)])


def angles_of(v):
    """(pan, tilt) of a direction vector."""
    x, y, z = v
    return math.degrees(math.atan2(x, y)), math.degrees(math.atan2(z, math.hypot(x, y)))


def camera_basis(pan, tilt):
    """Rows: the camera's right, up and forward axes in world coordinates."""
    fwd = direction(pan, tilt)
    p = math.radians(pan)
    right = np.array([math.cos(p), -math.sin(p), 0.0])
    up = np.cross(right, fwd)
    return np.stack([right, up, fwd])


def project(cam, pan, tilt, point):
    """Pixel (u, v) of a world point, or None if it is behind the camera."""
    x, y, z = camera_basis(pan, tilt) @ np.asarray(point, float)
    if z <= 1e-9:
        return None
    cx, cy = cam.center
    return cx + cam.focal * x / z, cy - cam.focal * y / z


def unproject(cam, pan, tilt, u, v):
    """World direction of a pixel seen with the mount at (pan, tilt)."""
    cx, cy = cam.center
    ray = np.array([(u - cx) / cam.focal, (cy - v) / cam.focal, 1.0])
    return camera_basis(pan, tilt).T @ (ray / np.linalg.norm(ray))


def angle_between(a, b):
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def in_view(cam, uv):
    return uv is not None and 0 <= uv[0] < cam.width and 0 <= uv[1] < cam.height


def image_motion(cam, before, after):
    """2x3 affine moving pixels of the frame taken at `before` (pan, tilt) to the frame taken at `after`.

    This is what CameraMotion estimates from optical flow on real video; on the gimbal the encoders give
    it exactly. A pure rotation is a homography, which the tracker's filters cannot take, so an affine is
    fitted to it over the middle half of the frame, where a tracked drone is kept. Over the whole frame
    the 22 degree lens's perspective would leave about 0.7 px of error at the centre per degree turned.
    """
    us, vs = np.meshgrid(np.linspace(0.25, 0.75, 5) * cam.width, np.linspace(0.25, 0.75, 5) * cam.height)
    src, dst = [], []
    for u, v in zip(us.ravel(), vs.ravel()):
        q = project(cam, *after, unproject(cam, *before, u, v))
        if q is not None:
            src.append((u, v))
            dst.append(q)
    A, *_ = np.linalg.lstsq(np.hstack([np.array(src), np.ones((len(src), 1))]), np.array(dst), rcond=None)
    return A.T


# --- the mount ------------------------------------------------------------------------------------

@dataclass
class Mount:
    """Two-axis mount with angle limits, a slew-rate limit, and a delay between command and motion."""

    pan: float = 0.0
    tilt: float = 0.0
    delay: float = DELAY_S
    max_rate: float = MAX_RATE
    pan_limits: tuple = PAN_LIMITS
    tilt_limits: tuple = TILT_LIMITS
    t: float = 0.0
    _queue: deque = field(default_factory=deque)  # (time it takes effect, pan, tilt)
    _goal: tuple = None

    def __post_init__(self):
        self.pan, self.tilt = self.clamp(self.pan, self.tilt)
        self._goal = (self.pan, self.tilt)

    def clamp(self, pan, tilt):
        return min(max(pan, self.pan_limits[0]), self.pan_limits[1]), min(max(tilt, self.tilt_limits[0]), self.tilt_limits[1])

    def command(self, pan, tilt):
        """Ask for an angle now; the mount starts moving towards it `delay` seconds later."""
        pan = (pan + 180.0) % 360.0 - 180.0
        self._queue.append((self.t + self.delay, *self.clamp(pan, tilt)))

    def step(self, dt):
        self.t += dt
        while self._queue and self._queue[0][0] <= self.t + 1e-12:
            _, *goal = self._queue.popleft()
            self._goal = tuple(goal)
        limit = self.max_rate * dt
        self.pan += max(-limit, min(limit, self._goal[0] - self.pan))
        self.tilt += max(-limit, min(limit, self._goal[1] - self.tilt))

    def advance(self, seconds, steps=PHYSICS_STEPS):
        for _ in range(steps):
            self.step(seconds / steps)


# --- drone paths ----------------------------------------------------------------------------------

def _hover(t, rng_wobble):
    return np.array([0.0, 40.0, 12.0]) + rng_wobble(t)


def _straight(t, _):
    # Crossing left to right at 20 m/s, 30 m away: about 38 deg/s at its fastest (gimbal_design.html).
    return np.array([-60.0 + 20.0 * t, 30.0, 8.0])


def _circle(t, _):
    # 15 m circle around a point 50 m north, 10 m/s.
    w = 10.0 / 15.0
    return np.array([15.0 * math.sin(w * t), 50.0 + 15.0 * math.cos(w * t), 15.0 + 2.0 * math.sin(0.5 * t)])


def _turn(t, _):
    # Straight at 15 m/s, then a sharp 90 degree turn towards the camera at t = 3 s (radius 5 m).
    v, t0, r = 15.0, 3.0, 5.0
    start = np.array([-45.0, 50.0, 10.0])
    if t <= t0:
        return start + np.array([v * t, 0.0, 0.0])
    corner = start + np.array([v * t0, 0.0, 0.0])
    arc_t = (math.pi / 2) * r / v
    if t <= t0 + arc_t:
        a = (t - t0) * v / r
        return corner + np.array([r * math.sin(a), -r * (1 - math.cos(a)), 0.0])
    return corner + np.array([r, -r - v * (t - t0 - arc_t), 0.0])


PATHS = {"hover": _hover, "straight": _straight, "circle": _circle, "turn": _turn}
DURATION_S = 6.0


def make_wobble(rng):
    """Slow gust drift for the hovering drone, about 0.5 m."""
    f = rng.uniform(0.2, 0.6, size=(3, 3))
    ph = rng.uniform(0, 2 * math.pi, size=(3, 3))
    return lambda t: 0.5 * np.array([np.mean(np.sin(2 * math.pi * f[i] * t + ph[i])) for i in range(3)])


# --- one run --------------------------------------------------------------------------------------

@dataclass
class Result:
    path: str
    mode: str
    errors: np.ndarray  # pointing error per frame, degrees
    visible: np.ndarray  # drone inside the image, per frame

    def row(self):
        e = self.errors
        return {"path": self.path, "aim": self.mode, "mean_deg": float(np.mean(e)),
                "median_deg": float(np.median(e)), "p95_deg": float(np.percentile(e, 95)),
                "max_deg": float(np.max(e)), "in_view_pct": 100.0 * float(np.mean(self.visible))}


def simulate(path, mode, seed=0, duration=DURATION_S, fps=FPS, delay=DELAY_S, lead=None,
             noise_px=DETECTION_NOISE_PX, miss_rate=MISS_RATE, q=1.0):
    """Fly `path` with the mount aiming in `mode` ("current" or "forecast"). Deterministic for a seed.

    Both modes see the same drone, noise and missed frames for a given seed.
    lead: how far ahead the forecast aims, seconds. Default: exactly the mount delay, which the real rig
    will only know as well as it is measured; set it apart from `delay` to see what a wrong guess costs.
    """
    rng = np.random.default_rng(seed)
    wobble = make_wobble(rng)
    where = lambda t: PATHS[path](t, wobble)  # noqa: E731
    cam = Camera(WIDTH, HEIGHT, HFOV)
    mount = Mount(*angles_of(where(0.0)), delay=delay)  # cued onto the drone at the start
    tracker = DistanceTracker(fps, WIDTH, q=q)
    follower = TargetFollower(fps, WIDTH, q=q)
    lead_frames = max(1, round((delay if lead is None else lead) * fps))

    n = int(round(duration * fps))
    noise = rng.normal(0.0, noise_px, size=(n, 2))
    missed = rng.random(n) < miss_rate
    errors, visible = np.zeros(n), np.zeros(n, bool)
    prev_pose = None
    for k in range(n):
        t = k / fps
        drone = where(t)
        pose = (mount.pan, mount.tilt)  # what the encoders report as the frame is taken
        errors[k] = angle_between(direction(*pose), drone)
        uv = project(cam, *pose, drone)
        visible[k] = in_view(cam, uv)

        detections = []
        if visible[k] and not missed[k]:
            size = max(MIN_BOX_PX, cam.focal * DRONE_SPAN_M / np.linalg.norm(drone))
            u, v = uv[0] + noise[k, 0], uv[1] + noise[k, 1]
            detections.append(TrackedBox(None, 0.6, (u - size / 2, v - size / 2, u + size / 2, v + size / 2)))

        motion = image_motion(cam, prev_pose, pose) if prev_pose is not None else np.array([[1.0, 0, 0], [0, 1.0, 0]])
        prev_pose = pose
        hit = follower.update(tracker.update(detections, motion), motion)

        aim = None
        if mode == "current":
            if hit is not None:
                aim = hit.center
        elif mode == "forecast":
            fc = follower.forecast(lead_frames)
            if fc is not None:
                aim = tuple(fc[-1][0])
            elif hit is not None:
                aim = hit.center
        else:
            raise ValueError(f"unknown mode {mode!r}")
        if aim is not None:
            mount.command(*angles_of(unproject(cam, *pose, *aim)))
        mount.advance(1.0 / fps)
    return Result(path, mode, errors, visible)


# --- report ---------------------------------------------------------------------------------------

def table(rows):
    head = "| Path | Aim at | Mean error | Median | 95th pct | Max | Drone in view |"
    lines = [head, "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['path']} | {r['aim']} | {r['mean_deg']:.2f}° | {r['median_deg']:.2f}° | "
                     f"{r['p95_deg']:.2f}° | {r['max_deg']:.2f}° | {r['in_view_pct']:.1f}% |")
    return "\n".join(lines)


def plot(results, path, out, fps=FPS, size=(900, 420)):
    """Pointing error over time for one path, both modes, drawn with OpenCV (no plotting library)."""
    W, H = size
    left, right, top, bottom = 70, 20, 40, 50
    img = np.full((H, W, 3), 255, np.uint8)
    series = [r for r in results if r.path == path]
    ymax = max(1.0, max(float(np.percentile(r.errors, 99.5)) for r in series) * 1.1)
    n = max(len(r.errors) for r in series)
    X = lambda i: int(left + (W - left - right) * i / max(n - 1, 1))  # noqa: E731
    Y = lambda e: int(top + (H - top - bottom) * (1 - min(e, ymax) / ymax))  # noqa: E731
    grey, ink = (210, 210, 210), (60, 60, 60)
    for k in range(6):
        e = ymax * k / 5
        cv2.line(img, (left, Y(e)), (W - right, Y(e)), grey, 1)
        cv2.putText(img, f"{e:.1f}", (8, Y(e) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    for s in range(int(n / fps) + 1):
        x = X(s * fps)
        cv2.line(img, (x, H - bottom), (x, H - bottom + 5), ink, 1)
        cv2.putText(img, f"{s} s", (x - 10, H - bottom + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    cv2.line(img, (left, top), (left, H - bottom), ink, 1)
    cv2.line(img, (left, H - bottom), (W - right, H - bottom), ink, 1)
    colours = {"current": (32, 140, 230), "forecast": (160, 90, 20)}  # BGR: amber-ish, blue
    for r in series:
        pts = np.array([(X(i), Y(e)) for i, e in enumerate(r.errors)], np.int32)
        cv2.polylines(img, [pts], False, colours.get(r.mode, ink), 2, cv2.LINE_AA)
    for j, r in enumerate(series):
        y = top + 4 + 20 * j
        cv2.line(img, (W - right - 190, y), (W - right - 160, y), colours.get(r.mode, ink), 3)
        cv2.putText(img, f"aim at {r.mode}", (W - right - 152, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ink, 1, cv2.LINE_AA)
    cv2.putText(img, f"Pointing error (deg), path: {path}, {DELAY_S * 1000:.0f} ms mount delay",
                (left, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ink, 1, cv2.LINE_AA)
    cv2.imwrite(str(out), img)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", nargs="+", default=list(PATHS), choices=list(PATHS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration", type=float, default=DURATION_S, help="seconds per path")
    parser.add_argument("--delay", type=float, default=DELAY_S, help="mount delay, seconds")
    parser.add_argument("--lead", type=float, default=None,
                        help="how far ahead the forecast aims, seconds (default: the same as --delay)")
    parser.add_argument("--plot-path", default="turn", choices=list(PATHS), help="path drawn in the plot")
    parser.add_argument("--out", default=str(HERE / "results"))
    args = parser.parse_args()

    results = [simulate(p, m, seed=args.seed, duration=args.duration, delay=args.delay, lead=args.lead)
               for p in args.paths for m in ("current", "forecast")]
    rows = [r.row() for r in results]
    print(f"seed {args.seed}, {args.duration:g} s per path, {FPS:g} fps, {HFOV}° lens, "
          f"{args.delay * 1000:.0f} ms delay, forecast {1000 * (args.delay if args.lead is None else args.lead):.0f} ms ahead, {MAX_RATE:g}°/s, detection noise {DETECTION_NOISE_PX} px, "
          f"{100 * MISS_RATE:.1f}% missed frames\n")
    print(table(rows))

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    with open(out / "sim_aiming.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    if args.plot_path in args.paths:
        plot(results, args.plot_path, out / "sim_aim_error.png")
        print(f"\nsaved {out / 'sim_aiming.csv'} and {out / 'sim_aim_error.png'}")
    else:
        print(f"\nsaved {out / 'sim_aiming.csv'}")


if __name__ == "__main__":
    main()
