"""Measure and calibrate the forecast-uncertainty ellipse (ELLIPSE_SIGMA).

track_hud.py draws an ellipse with semi-axes ``sigma * sqrt(eigenvalues)``
of the Kalman forecast covariance. A future position falls inside it iff its
squared Mahalanobis distance ``d2 = e^T P^-1 e`` satisfies ``d2 <= sigma^2``.
This script replays the KalmanCV filter over existing pointing CSVs
(detector output = pseudo-ground-truth, same caveat as predict_motion.py),
collects d2 at several horizons, and reports:

- actual coverage of the current sigma (default 0.62) per horizon,
- the sigma that would give 90% coverage, tuned on drone_short_1/2 and
  evaluated on the held-out drone.mp4 + drone_short_3 (the repo's split).

Camera motion between the forecast time and the horizon is applied with
hindsight (cached ``*_camera_motion.npy``), exactly like predict_motion.py's
evaluate(); live, that future camera motion is unknown, so these coverages
are an upper bound on live coverage.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from common import PROJECT_ROOT
from predict_motion import KalmanCV, camera_motion_for, load_track, to3

HERE = PROJECT_ROOT
TUNE_VIDEOS = ["drone_short_1", "drone_short_2"]
EVAL_VIDEOS = ["drone", "drone_short_3"]
FPS = 30.0  # all repo drone videos are 30 fps (verified with ffprobe)


def forecast_mahalanobis(pos, ids, motion, fps, horizons_s, q=1.0, r=2.0,
                         max_gap_s=1.0, warmup=5):
    """Squared Mahalanobis distances of forecast errors, per horizon (seconds).

    Mirrors predict_motion.evaluate(): same filter resets (identity change or
    gap > max_gap_s), same warmup, same hindsight camera-motion mapping of
    the forecast into the future frame. The covariance is mapped with the
    linear part of that transform: P' = M P M^T.
    """
    n = len(pos)
    steps = {h: max(1, round(h * fps)) for h in horizons_s}
    H3 = [to3(motion[i]) for i in range(n)]
    d2 = {h: [] for h in horizons_s}
    f, last_seen, last_id = None, -10 ** 9, None
    for t in range(n):
        if f is not None:
            f.warp(motion[t])
            f.predict()
        seen = not np.isnan(pos[t, 0])
        if seen:
            if f is None or ids[t] != last_id or t - last_seen > max_gap_s * fps:
                f = KalmanCV(q=q, r=r)
                f.init(pos[t])
            else:
                f.update(pos[t])
            last_seen, last_id = t, ids[t]
        if f is None or f.updates < warmup or t - last_seen > max_gap_s * fps:
            continue
        fc = f.forecast(max(steps.values()))
        for h, s in steps.items():
            u = t + s
            if u >= n or np.isnan(pos[u, 0]) or ids[u] != ids[last_seen]:
                continue
            T = np.eye(3)
            for i in range(t + 1, u + 1):
                T = H3[i] @ T
            mean = T @ np.append(fc[s - 1][0], 1)
            cov = T[:2, :2] @ fc[s - 1][1] @ T[:2, :2].T
            e = pos[u] - mean[:2]
            try:
                d2[h].append(float(e @ np.linalg.inv(cov) @ e))
            except np.linalg.LinAlgError:
                continue
    return {h: np.array(v) for h, v in d2.items()}


def coverage(d2, sigma):
    """Fraction of outcomes inside the sigma ellipse."""
    return float(np.mean(d2 <= sigma ** 2)) if len(d2) else float("nan")


def sigma_for_coverage(d2, target=0.90):
    """Smallest sigma whose ellipse covers ``target`` of the outcomes."""
    return float(math.sqrt(np.quantile(d2, target))) if len(d2) else float("nan")


def collect(stems, horizons_s, results_dir=None):
    results_dir = results_dir or (HERE / "results")
    per_video = {}
    for stem in stems:
        pos, ids = load_track(results_dir / f"{stem}_hud_pointing.csv")
        motion = camera_motion_for(HERE / "videos" / f"{stem}.mp4", results_dir)
        per_video[stem] = forecast_mahalanobis(pos, ids, motion, FPS, horizons_s)
    pooled = {h: np.concatenate([per_video[s][h] for s in stems]) for h in horizons_s}
    return per_video, pooled


def report(sigma=0.62, horizons_s=(0.25, 0.5, 1.0)):
    tune_per, tune_pool = collect(TUNE_VIDEOS, horizons_s)
    eval_per, eval_pool = collect(EVAL_VIDEOS, horizons_s)
    out = {"sigma_current": sigma, "tune_videos": TUNE_VIDEOS, "eval_videos": EVAL_VIDEOS,
           "horizons": {}}
    for h in horizons_s:
        tuned = sigma_for_coverage(tune_pool[h], 0.90)
        out["horizons"][str(h)] = {
            "tune_n": int(len(tune_pool[h])),
            "eval_n": int(len(eval_pool[h])),
            "coverage_current_tune": round(coverage(tune_pool[h], sigma), 4),
            "coverage_current_eval": round(coverage(eval_pool[h], sigma), 4),
            "coverage_current_eval_per_video": {
                s: round(coverage(eval_per[s][h], sigma), 4) for s in EVAL_VIDEOS},
            "sigma90_tuned": round(tuned, 4),
            "coverage_tuned_on_eval": round(coverage(eval_pool[h], tuned), 4),
            "sigma90_eval_oracle": round(sigma_for_coverage(eval_pool[h], 0.90), 4),
        }
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sigma", type=float, default=0.62, help="current ELLIPSE_SIGMA")
    parser.add_argument("--json", help="also write the report to this JSON file")
    args = parser.parse_args(argv)
    out = report(args.sigma)
    print(f"current sigma = {args.sigma} (ellipse drawn at the --lead horizon, default 1.0 s)")
    print(f"tune on {TUNE_VIDEOS}, held-out eval on {EVAL_VIDEOS}; pseudo-GT, hindsight camera motion")
    for h, m in out["horizons"].items():
        print(f"horizon {h}s: coverage now tune={m['coverage_current_tune']:.1%} "
              f"eval={m['coverage_current_eval']:.1%} "
              f"(per video {m['coverage_current_eval_per_video']}); "
              f"sigma90 tuned={m['sigma90_tuned']} -> eval coverage "
              f"{m['coverage_tuned_on_eval']:.1%} (oracle sigma90={m['sigma90_eval_oracle']}); "
              f"n tune={m['tune_n']} eval={m['eval_n']}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    main()
