"""Score trackers against the labelled positions in labels/ (see label_videos.py).

    python evaluate_tracking.py
    python evaluate_tracking.py --trackers distance configs/botsort_drone.yaml

What is scored is the followed target, i.e. what the robot would point at, not every box on screen.
Clips without any drone measure false alarms. Results go to results/tracking_eval.csv.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from label_videos import is_reviewed
from predict_motion import to3
from tracking import DISTANCE, TargetFollower, track_frames

HERE = Path(__file__).parent
MODEL = "runs/drone/drone_yolo26s_20k/weights/best.pt"
DRONE_VIDEOS = ["drone", "drone_short_1", "drone_short_2", "drone_short_3"]
EMPTY_VIDEOS = ["street-traffic", "person-bicycle-car"]
HORIZONS_S = [0.25, 0.5, 1.0]
MIN_TOLERANCE_PX = 10.0  # labels of a 10 px drone are only good to a few pixels


def follow_video(model, video, tracker, conf):
    """Run the tracker and follower. Returns (hits, forecasts, motions, follower, fps).

    hits[t] is the followed TrackedBox or None; forecasts[t] the predicted positions up to 1 s ahead or None.
    """
    fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 30
    follower, hits, forecasts, motions = None, [], [], []
    for img, boxes, A in track_frames(model, str(video), tracker, conf, fps):
        follower = follower or TargetFollower(fps, img.shape[1])
        hits.append(follower.update(boxes, A))
        fc = follower.forecast(round(max(HORIZONS_S) * fps))
        forecasts.append(None if fc is None else np.array([p for p, _ in fc]))
        motions.append(A)
    return hits, forecasts, motions, follower, fps


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def is_on_target(hit, label_box):
    size = math.sqrt((label_box[2] - label_box[0]) * (label_box[3] - label_box[1]))
    return math.dist(hit.center, center(label_box)) <= max(MIN_TOLERANCE_PX, size)


def score_position(hits, frames):
    """Counts over the labelled frames: drone visible, on target, wrong place, missed."""
    n = {"visible": 0, "on": 0, "wrong": 0, "missed": 0}
    for k, label in frames.items():
        hit, box = hits[int(k)], label["box"]
        n["visible"] += box is not None
        if hit is None:
            n["missed"] += box is not None
        elif box is not None and is_on_target(hit, box):
            n["on"] += 1
        else:
            n["wrong"] += 1
    return n


def id_changes(hits, cuts):
    """How often the followed ID changes within one continuous shot."""
    changes, last, last_t = 0, None, None
    for t, hit in enumerate(hits):
        if hit is None:
            continue
        if last is not None and hit.id != last and not any(last_t < c <= t for c in cuts):
            changes += 1
        last, last_t = hit.id, t
    return changes


def forecast_errors(forecasts, motions, frames, cuts, fps):
    """Distance (px) from each forecast to the label it was aiming at, per horizon."""
    errors = {h: [] for h in HORIZONS_S}
    for k, label in frames.items():
        for h in HORIZONS_S:
            steps, target = max(1, round(h * fps)), int(k)
            start = target - steps
            if label["box"] is None or start < 0 or any(start < c <= target for c in cuts) or forecasts[start] is None:
                continue
            T = np.eye(3)
            for i in range(start + 1, target + 1):  # carry the forecast through the camera's own motion
                T = to3(motions[i]) @ T
            p = T @ np.append(forecasts[start][steps - 1], 1)
            errors[h].append(math.dist(p[:2], center(label["box"])))
    return errors


def evaluate(model, tracker, conf):
    name = Path(tracker).stem
    rows, pooled = [], {h: [] for h in HORIZONS_S}
    total = dict.fromkeys(("visible", "on", "wrong", "missed", "id_changes", "restarts", "shots"), 0)
    for stem in DRONE_VIDEOS:
        data = json.loads((HERE / "labels" / f"{stem}.json").read_text())
        hits, forecasts, motions, follower, fps = follow_video(model, HERE / "videos" / data["video"], tracker, conf)
        n = score_position(hits, data["frames"])
        n.update(id_changes=id_changes(hits, data["cuts"]), restarts=follower.restarts, shots=len(data["cuts"]) + 1)
        errors = forecast_errors(forecasts, motions, data["frames"], data["cuts"], fps)
        for h in HORIZONS_S:
            pooled[h] += errors[h]
        for key in total:
            total[key] += n[key]
        rows.append(result_row(name, stem, n, errors))
    rows.append(result_row(name, "all", total, pooled))
    for stem in EMPTY_VIDEOS:
        hits, *_ = follow_video(model, HERE / "videos" / f"{stem}.mp4", tracker, conf)
        alarms = sum(h is not None for h in hits)
        rows.append({"tracker": name, "video": stem, "false_alarm_pct": pct(alarms, len(hits))})
    return rows


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def result_row(tracker, video, n, errors):
    out = {"tracker": tracker, "video": video, "labelled_visible": n["visible"],
           "on_target_pct": pct(n["on"], n["visible"]), "missed_pct": pct(n["missed"], n["visible"]),
           "wrong_frames": n["wrong"], "id_changes": n["id_changes"], "filter_restarts": n["restarts"],
           "shots": n["shots"]}
    for h, e in errors.items():
        out[f"err_{h}s_mean"] = round(float(np.mean(e)), 1) if e else None
        out[f"err_{h}s_median"] = round(float(np.median(e)), 1) if e else None
        out[f"err_{h}s_n"] = len(e)
    return out


def review_status():
    frames = [f for v in DRONE_VIDEOS
              for f in json.loads((HERE / "labels" / f"{v}.json").read_text())["frames"].values()]
    return sum(map(is_reviewed, frames)), len(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trackers", nargs="+",
                        default=[DISTANCE, "configs/botsort_drone.yaml", "configs/bytetrack_drone.yaml"])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--device", help='where the detector runs, e.g. "cpu", "0" or "mps"')
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "tracking_eval.csv")
    args = parser.parse_args()

    from ultralytics import YOLO  # slow import, not needed by the tests
    rows = []
    for tracker in args.trackers:
        model = YOLO(args.model)
        if args.device:
            model.overrides["device"] = args.device
        for r in evaluate(model, tracker, args.conf):
            rows.append(r)
            print("  ".join(f"{k}={v}" for k, v in r.items() if v is not None and not k.endswith("_n")), flush=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)

    done, total = review_status()
    print(f"saved {args.out}")
    if done < total:
        print(f"NOTE: a person has reviewed {done} of {total} labels. The rest are drafts made with the same "
              "detector, so treat these numbers as provisional.")


if __name__ == "__main__":
    main()
