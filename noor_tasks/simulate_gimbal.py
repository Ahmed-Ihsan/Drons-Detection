"""Pan/tilt simulator: test aiming without the hardware.

    python -m noor_tasks.simulate_gimbal

A drone flies a known path, a virtual camera on a pan/tilt mount sees it, and the project's own
DistanceTracker and TargetFollower decide where to aim. Two modes are compared: aiming at where the drone
was seen, and aiming at the forecast for the moment the mount will have moved. The true position is known,
so the aiming error is exact. Same seed, same numbers.

World axes: x right, y forward (pan 0), z up, in metres from the mount. Angles are degrees.
"""

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

from camera import Camera
from tracking import DistanceTracker, TargetFollower, TrackedBox

RESULTS = Path(__file__).parent / "results"

# docs/gimbal_design.html (CVR-001)
FPS = 30
CAMERA = Camera(640, 480, 22.2)
PAN_LIMITS, TILT_LIMITS = (-150.0, 150.0), (-10.0, 80.0)
MAX_SPEED = 340.0  # deg/s, no-load
DELAY = 0.085  # s, from picture to motion
DRONE_SIZE = 0.35  # m
# nots.md, measured on the real detector
NOISE_PX, MISS_RATE = 0.3, 0.015
CONFIDENCE = 0.8  # any value above the tracker's threshold for a new track

SUBSTEPS = 20  # mount steps per camera frame, 1.7 ms each
DURATION = 10.0  # s
SETTLE = 1.0  # s at the start, left out of the error while the tracker confirms the drone
MODES = ("current", "forecast")


# --- Drone paths: position in metres at each time ---

def hover(t, rng):
    phase = rng.uniform(0, 2 * math.pi, 3)
    sway = [0.3 * np.sin(2 * math.pi * f * t + p) for f, p in zip((0.2, 0.15, 0.25), phase)]
    return np.stack([sway[0], 30 + sway[1], 10 + sway[2]], axis=1)


def straight(t, rng):
    """Crosses at 20 m/s, 30 m away at the closest: about 38 deg/s, the case in the design sheet."""
    return np.stack([20 * (t - DURATION / 2), np.full_like(t, 30), np.full_like(t, 10)], axis=1)


def circle(t, rng):
    a = t * 12 / 15  # 12 m/s on a 15 m radius
    return np.stack([15 * np.sin(a), 40 - 15 * np.cos(a), np.full_like(t, 12)], axis=1)


def turn(t, rng):
    """15 m/s across, then straight back the other way and climbing, within 0.3 s."""
    s = np.clip((t - DURATION / 2) / 0.3, 0, 1)
    v = np.stack([15 - 30 * s, np.zeros_like(t), 4 * s], axis=1)
    return np.array([-37.5, 35, 10]) + integrate(v, t)


def random_walk(t, rng):
    """Speed wanders around zero with 6 m/s spread per axis, and a pull keeps the drone near its area."""
    home, p, v = np.array([0.0, 40.0, 15.0]), np.array([0.0, 40.0, 15.0]), np.zeros(3)
    spread, memory, dt = np.array([6.0, 6.0, 3.0]), 1.5, t[1] - t[0]
    out = []
    for kick in rng.normal(size=(len(t), 3)):
        v = v - v * dt / memory + spread * math.sqrt(2 * dt / memory) * kick + 0.1 * (home - p) * dt
        p = p + v * dt
        out.append(p)
    return np.array(out)


def integrate(v, t):
    return np.cumsum(v, axis=0) * (t[1] - t[0])


PATHS = {"hover": hover, "straight": straight, "circle": circle, "turn": turn, "random": random_walk}


# --- Geometry ---

def direction(pan, tilt):
    """Unit vector the camera looks along."""
    p, e = math.radians(pan), math.radians(tilt)
    return np.array([math.sin(p) * math.cos(e), math.cos(p) * math.cos(e), math.sin(e)])


def angles_to(v):
    return math.degrees(math.atan2(v[0], v[1])), math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))


def axes(pan, tilt):
    """Rows: the camera's right, down and forward directions in the world."""
    p = math.radians(pan)
    right, forward = np.array([math.cos(p), -math.sin(p), 0.0]), direction(pan, tilt)
    return np.stack([right, np.cross(forward, right), forward])


def project(camera, pose, v):
    """Pixel where a world direction appears, or None if it is behind the camera."""
    x, y, z = axes(*pose) @ v
    cx, cy = camera.center
    return (cx + camera.focal * x / z, cy + camera.focal * y / z) if z > 0 else None


def unproject(camera, pose, pixel):
    """(pan, tilt) in the world of a pixel."""
    cx, cy = camera.center
    return angles_to(np.array([pixel[0] - cx, pixel[1] - cy, camera.focal]) @ axes(*pose))


def image_motion(camera, before, after):
    """2x3 affine that moves the previous image onto the current one when only the mount has turned.

    The tracker needs it to tell the drone's motion from the camera's. On the robot it comes from optical
    flow or the encoders. Exact at the image centre, and within a pixel or so elsewhere for small turns.
    """
    cx, cy = camera.center
    src = [(cx, cy), (cx + 50, cy), (cx, cy + 50)]
    dst = []
    for u, v in src:
        ray = np.array([u - cx, v - cy, camera.focal]) @ axes(*before)
        dst.append(project(camera, after, ray))
    if None in dst:
        return np.array([[1.0, 0, 0], [0, 1.0, 0]])
    return cv2.getAffineTransform(np.array(src, np.float32), np.array(dst, np.float32))


# --- Mount ---

class Mount:
    """Turns towards the last command at up to MAX_SPEED, DELAY seconds after the picture it came from."""

    def __init__(self, pan, tilt, delay=DELAY, max_speed=MAX_SPEED):
        self.pan, self.tilt = self.clamp(pan, tilt)
        self.goal = self.pan, self.tilt
        self.delay, self.max_speed = delay, max_speed
        self.pending = []  # (time it takes effect, goal), oldest first

    @staticmethod
    def clamp(pan, tilt):
        return min(max(pan, PAN_LIMITS[0]), PAN_LIMITS[1]), min(max(tilt, TILT_LIMITS[0]), TILT_LIMITS[1])

    @property
    def pose(self):
        return self.pan, self.tilt

    def command(self, pictured_at, pan, tilt):
        self.pending.append((pictured_at + self.delay, self.clamp(pan, tilt)))

    def step(self, now, dt):
        """Advance to time `now`, dt after the last step."""
        while self.pending and self.pending[0][0] <= now + 1e-9:
            self.goal = self.pending.pop(0)[1]
        reach = self.max_speed * dt
        self.pan += min(max(self.goal[0] - self.pan, -reach), reach)
        self.tilt += min(max(self.goal[1] - self.tilt, -reach), reach)


# --- The loop ---

def see(camera, pose, position, rng):
    """What the detector reports for one frame: a noisy box, or nothing."""
    missed, noise = rng.random() < MISS_RATE, rng.normal(0, NOISE_PX, 2)  # drawn every time, so modes stay comparable
    pixel = project(camera, pose, position)
    if missed or not in_view(camera, pixel):
        return []
    x, y = np.add(pixel, noise)
    half = DRONE_SIZE / np.linalg.norm(position) * camera.focal / 2
    return [TrackedBox(None, CONFIDENCE, (x - half, y - half, x + half, y + half))]


def in_view(camera, pixel):
    return pixel is not None and 0 <= pixel[0] < camera.width and 0 <= pixel[1] < camera.height


def aim_point(follower, hit, mode, lead):
    """Pixel to aim at in the current frame, or None to leave the mount where it is going."""
    if mode == "current":
        return hit and hit.center
    steps = lead * FPS
    forecast = follower.forecast(max(1, math.ceil(steps)))
    if forecast is None:
        return hit and hit.center
    points = [follower.expected] + [p for p, _ in forecast]
    i = min(int(steps), len(points) - 2)
    return tuple(points[i] + (steps - i) * (np.asarray(points[i + 1]) - points[i]))


def simulate(path, mode, seed, camera=CAMERA, delay=DELAY):
    """Fly one path. Returns an array of (time, aiming error in degrees, 1 if the drone is in the picture)."""
    path_rng, detector_rng = np.random.default_rng([seed, 0]), np.random.default_rng([seed, 1])
    dt = 1 / (FPS * SUBSTEPS)
    times = np.arange(round(DURATION / dt)) * dt
    positions = PATHS[path](times, path_rng)

    mount = Mount(*angles_to(positions[0]), delay=delay)  # someone has pointed it at the drone
    tracker, follower = DistanceTracker(FPS, camera.width), TargetFollower(FPS, camera.width)
    pose_before, log = mount.pose, []
    for i, (now, position) in enumerate(zip(times, positions)):
        if i:
            mount.step(now, dt)
        if i % SUBSTEPS == 0:
            pose = mount.pose
            motion = image_motion(camera, pose_before, pose)
            boxes = tracker.update(see(camera, pose, position, detector_rng), motion)
            hit = follower.update(boxes, motion)
            target = aim_point(follower, hit, mode, delay)
            if target is not None:
                mount.command(now, *unproject(camera, pose, target))
            pose_before = pose
        cos = float(direction(*mount.pose) @ position / np.linalg.norm(position))
        error = math.degrees(math.acos(min(1.0, max(-1.0, cos))))
        log.append((now, error, in_view(camera, project(camera, mount.pose, position))))
    return np.array(log, float)


def score(logs):
    errors = np.concatenate([log[log[:, 0] >= SETTLE, 1] for log in logs])
    return {"rms_deg": math.sqrt(np.mean(errors ** 2)), "median_deg": np.median(errors),
            "p95_deg": np.percentile(errors, 95), "within_1deg_pct": 100 * np.mean(errors <= 1),
            "in_view_pct": 100 * np.mean(np.concatenate([log[:, 2] for log in logs]))}


def per_frame(log):
    """Mean over each camera frame. Within one, the error saws up and down as the drone moves and the mount steps."""
    return log.reshape(-1, SUBSTEPS, 3).mean(axis=1)


def plot(logs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e1e0d9"
    colors, names = {"current": "#f47230", "forecast": "#257de0"}, {"current": "Aim at current position",
                                                                    "forecast": "Aim at forecast"}
    plt.rcParams.update({"font.family": "sans-serif", "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted})
    fig, axs = plt.subplots(len(PATHS), 1, figsize=(9, 11), sharex=True, facecolor="#fcfcfb")
    for ax, name in zip(axs, PATHS):
        for mode in MODES:
            log = per_frame(logs[name, mode][0])
            ax.plot(log[:, 0], log[:, 1], color=colors[mode], lw=1.6, label=names[mode])
        ax.set_facecolor("#fcfcfb")
        ax.set_title(name.capitalize(), loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(length=0)
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, DURATION)
        ax.set_ylabel("Error (°)")
    axs[-1].set_xlabel("Time (s)")
    fig.suptitle("Simulated aiming error, first run", x=0.01, ha="left", fontsize=13)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=10, help="runs per path, each with its own noise")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    logs = {(path, mode): [simulate(path, mode, args.seed + r) for r in range(args.runs)]
            for path in PATHS for mode in MODES}
    rows = [{"path": path, "mode": mode, **{k: round(float(v), 3) for k, v in score(runs).items()}}
            for (path, mode), runs in logs.items()]

    print(f"{'path':9} {'aim at':9} {'RMS':>7} {'median':>7} {'95%':>7} {'within 1°':>10} {'in view':>8}")
    for r in rows:
        print(f"{r['path']:9} {r['mode']:9} {r['rms_deg']:6.2f}° {r['median_deg']:6.2f}° {r['p95_deg']:6.2f}° "
              f"{r['within_1deg_pct']:9.1f}% {r['in_view_pct']:7.1f}%")
    with open(args.out / "simulator.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    with open(args.out / "simulator_errors.csv", "w", newline="") as f:  # what the plot shows, one row per frame
        w = csv.writer(f)
        w.writerow(["path", "mode", "time_s", "error_deg", "in_view_share"])
        for (path, mode), runs in logs.items():
            w.writerows([path, mode, f"{t:.3f}", f"{e:.4f}", round(v, 2)] for t, e, v in per_frame(runs[0]))
    plot(logs, args.out / "simulator.png")
    print(f"saved simulator.csv, simulator_errors.csv and simulator.png in {args.out}")


if __name__ == "__main__":
    main()
