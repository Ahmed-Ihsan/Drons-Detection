"""Short-horizon drone motion prediction in image space, with camera-motion compensation.

Library: KalmanCV / KalmanCA filters and CameraMotion (global affine between frames).
CLI: evaluate forecast error on a tracked video, e.g.
    python predict_motion.py --source videos/drone.mp4
using the per-frame target positions written by track_hud.py (results/<stem>_hud_pointing.csv).

Ground truth here is the detector's own output on later frames, so the numbers measure
how well the motion model forecasts the track, not absolute localisation accuracy.
"""

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

from common import PROJECT_ROOT, require_file, resolve_path, validate_positive

HERE = PROJECT_ROOT
DEFAULT_TUNE_VIDEOS = [HERE / "videos" / "drone_short_1.mp4", HERE / "videos" / "drone_short_2.mp4"]
DEFAULT_EVAL_VIDEOS = [HERE / "videos" / "drone.mp4", HERE / "videos" / "drone_short_3.mp4"]


class Kalman:
    """Linear Kalman filter on image coordinates; time unit is one frame."""

    order = 1  # 1 = constant velocity, 2 = constant acceleration

    def __init__(self, q=0.5, r=2.0):
        o = self.order
        n = 2 * (o + 1)  # state: [x, y, vx, vy(, ax, ay)]
        self.F = np.eye(n)
        for i in range(o + 1):
            for j in range(i + 1, o + 1):
                self.F[2 * i:2 * i + 2, 2 * j:2 * j + 2] = np.eye(2) / math.factorial(j - i)
        self.H = np.zeros((2, n))
        self.H[:, :2] = np.eye(2)
        # Discrete white-noise model on the next derivative (accel for CV, jerk for CA).
        g = np.array([1 / math.factorial(o + 1 - i) for i in range(o + 1)])
        G = np.kron(g.reshape(-1, 1), np.eye(2))
        self.Q = q ** 2 * G @ G.T
        self.R = r ** 2 * np.eye(2)
        self.x = None
        self.P = None
        self.updates = 0

    def init(self, z):
        n = self.F.shape[0]
        self.x = np.zeros(n)
        self.x[:2] = z
        self.P = np.diag([self.R[0, 0]] * 2 + [100.0] * 2 + [25.0] * (n - 4))
        self.updates = 1

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(len(self.x)) - K @ self.H) @ self.P
        self.updates += 1

    def warp(self, A):
        """Move the state into the next frame's coordinates (A: 2x3 affine, prev -> current)."""
        M, b = A[:, :2], A[:, 2]
        J = np.kron(np.eye(self.order + 1), M)
        self.x = J @ self.x
        self.x[:2] += b
        self.P = J @ self.P @ J.T

    def forecast(self, steps):
        """Positions and 2x2 covariances 1..steps frames ahead, assuming a static camera."""
        x, P, out = self.x.copy(), self.P.copy(), []
        for _ in range(steps):
            x = self.F @ x
            P = self.F @ P @ self.F.T + self.Q
            out.append((x[:2].copy(), P[:2, :2].copy()))
        return out


class KalmanCV(Kalman):
    order = 1


class KalmanCA(Kalman):
    order = 2


class Hold:
    """Baseline: the target stays where it was last seen."""

    def __init__(self, **_):
        self.x, self.updates = None, 0

    def init(self, z):
        self.x, self.updates = np.asarray(z, float), 1

    def predict(self):
        pass

    def update(self, z):
        self.x = np.asarray(z, float)
        self.updates += 1

    def warp(self, A):
        self.x = A[:, :2] @ self.x + A[:, 2]

    def forecast(self, steps):
        return [(self.x.copy(), np.zeros((2, 2)))] * steps


class CameraMotion:
    """Estimate the global affine (similarity) transform between consecutive frames."""

    def __init__(self, scale=0.5):
        self.scale = scale
        self.prev = None

    def __call__(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=self.scale, fy=self.scale)
        A = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        if self.prev is not None:
            p0 = cv2.goodFeaturesToTrack(self.prev, maxCorners=300, qualityLevel=0.01, minDistance=8)
            if p0 is not None and len(p0) >= 8:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None)
                ok = st.ravel() == 1
                if ok.sum() >= 8:
                    est, inl = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC,
                                                           ransacReprojThreshold=2.0)
                    # A shift of a quarter frame between consecutive frames is a scene cut, not motion.
                    if est is not None and inl.sum() >= 6 and np.hypot(*est[:, 2]) < 0.25 * g.shape[1]:
                        A = est
                        A[:, 2] /= self.scale
        self.prev = g
        return A


def to3(A):
    return np.vstack([A, [0, 0, 1]])


def camera_motion_for(video, cache_dir):
    cache = cache_dir / f"{Path(video).stem}_camera_motion.npy"
    if cache.exists():
        return np.load(cache)
    cap, cm, out = cv2.VideoCapture(str(video)), CameraMotion(), []
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video}")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(cm(frame))
    cap.release()
    out = np.array(out)
    np.save(cache, out)
    return out


def load_track(csv_path):
    rows = list(csv.DictReader(open(csv_path)))
    n = len(rows)
    pos = np.full((n, 2), np.nan)
    ids = np.full(n, -1)
    for r in rows:
        if r["track_id"]:
            f = int(r["frame"])
            pos[f] = float(r["cx"]), float(r["cy"])
            ids[f] = int(r["track_id"])
    return pos, ids


def evaluate(pos, ids, motion, fps, model_cls, compensate, horizons_s, max_gap_s=1.0, warmup=5, **kw):
    """Mean forecast error (px) at each horizon, with the camera motion known in hindsight."""
    n = len(pos)
    steps = [max(1, round(h * fps)) for h in horizons_s]
    H3 = [to3(motion[i]) if compensate else np.eye(3) for i in range(n)]
    errs = {s: [] for s in steps}
    f, last_seen, last_id = None, -10 ** 9, None
    for t in range(n):
        if f is not None:
            if compensate:
                f.warp(motion[t])
            f.predict()
        seen = not np.isnan(pos[t, 0])
        if seen:
            if f is None or ids[t] != last_id or t - last_seen > max_gap_s * fps:
                f = model_cls(**kw)
                f.init(pos[t])
            else:
                f.update(pos[t])
            last_seen, last_id = t, ids[t]
        if f is None or f.updates < warmup or t - last_seen > max_gap_s * fps:
            continue
        fc = f.forecast(max(steps))
        for s in steps:
            u = t + s
            if u >= n or np.isnan(pos[u, 0]) or ids[u] != ids[last_seen]:
                continue
            # Map the static-camera forecast into frame u using the camera motion t -> u.
            T = np.eye(3)
            for i in range(t + 1, u + 1):
                T = H3[i] @ T
            p = T @ np.append(fc[s - 1][0], 1)
            errs[s].append(np.hypot(*(p[:2] - pos[u])))
    return {s: np.array(e) for s, e in errs.items()}


def load_video(video, out_dir):
    stem = Path(video).stem
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video}")
    fps, w = cap.get(cv2.CAP_PROP_FPS) or 30, cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    cap.release()
    pos, ids = load_track(require_file(out_dir / f"{stem}_hud_pointing.csv",
                                       f"pointing CSV for {stem} (run track_hud.py first)"))
    return stem, fps, w, pos, ids, camera_motion_for(video, out_dir)


def tune(videos, out_dir, horizon=0.5):
    """Grid-search process noise q per model on the tuning videos (pooled mean error at `horizon`)."""
    data = [load_video(v, out_dir) for v in videos]
    best = {}
    for cls, grid in ((KalmanCV, [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0]),
                      (KalmanCA, [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0])):
        scores = []
        for q in grid:
            e = np.concatenate([evaluate(pos, ids, motion, fps, cls, True, [horizon], q=q, r=2.0)[max(1, round(horizon * fps))]
                                for _, fps, _, pos, ids, motion in data])
            scores.append((float(np.mean(e)), q))
            print(f"  tune {cls.__name__} q={q:<6} mean err @{horizon}s = {scores[-1][0]:.1f} px (n={len(e)})")
        best[cls] = min(scores)[1]
    return best


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune-on", nargs="+", default=None,
                        help="tuning videos (default: videos/drone_short_1.mp4 videos/drone_short_2.mp4)")
    parser.add_argument("--source", nargs="+", default=None,
                        help="evaluation videos, kept separate from the tuning videos "
                             "(default: videos/drone.mp4 videos/drone_short_3.mp4)")
    parser.add_argument("--horizons", type=float, nargs="+", default=[0.25, 0.5, 1.0],
                        help="forecast horizons in seconds")
    return parser


def parse_args(argv=None):
    """Parse and validate arguments (videos and their pointing CSVs must exist)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        for h in args.horizons:
            validate_positive("--horizons", h)
        def resolve_videos(values, defaults, label):
            if values is None:
                return [require_file(d, label) for d in defaults]
            return [require_file(resolve_path(v, v), label) for v in values]

        args.tune_on = resolve_videos(args.tune_on, DEFAULT_TUNE_VIDEOS, "tuning video")
        args.source = resolve_videos(args.source, DEFAULT_EVAL_VIDEOS, "evaluation video")
        out_dir = HERE / "results"
        for video in args.tune_on + args.source:
            require_file(out_dir / f"{video.stem}_hud_pointing.csv",
                         f"pointing CSV for {video.stem} (run track_hud.py first)")
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))
    return args


def main(argv=None):
    args = parse_args(argv)

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    best = tune(args.tune_on, out_dir)
    methods = [
        ("hold (no motion)", Hold, {}),
        (f"Kalman CV q={best[KalmanCV]}", KalmanCV, {"q": best[KalmanCV], "r": 2.0}),
        (f"Kalman CA q={best[KalmanCA]}", KalmanCA, {"q": best[KalmanCA], "r": 2.0}),
    ]
    rows = []
    for video in args.source:
        stem, fps, w, pos, ids, motion = load_video(video, out_dir)
        for name, cls, kw in methods:
            for comp in (False, True):
                errs = evaluate(pos, ids, motion, fps, cls, comp, args.horizons, **kw)
                for h, (s, e) in zip(args.horizons, errs.items()):
                    rows.append([stem, name, "yes" if comp else "no", h, len(e),
                                 float(np.mean(e)) if len(e) else np.nan,
                                 float(np.median(e)) if len(e) else np.nan, w])

    with open(out_dir / "prediction_eval.csv", "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["video", "method", "camera_comp", "horizon_s", "n", "mean_px", "median_px", "img_w"])
        cw.writerows(rows)

    # Pooled over all videos, weighted by number of forecasts.
    print(f"{'method':18} {'cam comp':8} " + " ".join(f"{h:>5.2f}s mean/median px" for h in args.horizons))
    for name, _, _ in methods:
        for comp in ("no", "yes"):
            cells = []
            for h in args.horizons:
                sel = [r for r in rows if r[1] == name and r[2] == comp and r[3] == h and r[4]]
                n = sum(r[4] for r in sel)
                mean = sum(r[4] * r[5] for r in sel) / n
                med = np.median([r[6] for r in sel])
                cells.append(f"{mean:7.1f} / {med:5.1f}       ")
            print(f"{name:18} {comp:8} " + " ".join(cells))
    print(f"saved {out_dir / 'prediction_eval.csv'}")


if __name__ == "__main__":
    main()
