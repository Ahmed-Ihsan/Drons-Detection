"""Compare the original drone model with the hard-negative retrain.

Place in the project root and run AFTER full training finishes:

    python compare_models.py --check-only   # verify files, run nothing
    python compare_models.py                # old vs new, same videos

Why: start_full_training.py already reports test-split mAP for the new
model, but the whole point of the 3,000 COCO hard negatives was cutting
false positives. This measures both models the same way Stage 1 did:

  * false positives/minute at conf 0.1 / 0.25 / 0.4 on the two held-out
    no-drone videos (original model: 309/min and 249/min at conf 0.1);
  * detection coverage (% frames with >=1 detection at conf 0.1 and 0.25)
    on the three short drone videos, so a model that "fixes" false
    positives by detecting nothing is caught.

One pass per video at conf=0.05 records every confidence; the rates at
higher thresholds are derived, exactly like measure_baseline.py. Results
go to results/model_comparison.md/.json and never overwrite the Stage 1
baseline report. Uses the GPU when torch sees one.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD_WEIGHTS = HERE / "runs" / "drone" / "drone_yolo26s_20k" / "weights" / "best.pt"
NEW_WEIGHTS = HERE / "runs" / "drone" / "drone_yolo26s_20k_hn" / "weights" / "best.pt"
NO_DRONE_VIDEOS = ["person-bicycle-car", "street-traffic"]
DRONE_VIDEOS = ["drone_short_1", "drone_short_2", "drone_short_3"]
THRESHOLDS = [0.1, 0.25, 0.4]
# Stage 1 baseline (measure_baseline.py, original model, conf 0.1)
BASELINE_FP_PER_MIN = {"person-bicycle-car": 309.37, "street-traffic": 249.0}


def fp_per_minute(confs, minutes, thresholds=THRESHOLDS):
    """False positives/minute at each threshold from recorded confidences."""
    if minutes <= 0:
        raise ValueError("minutes must be positive")
    return {str(t): round(sum(1 for c in confs if c >= t) / minutes, 2)
            for t in thresholds}


def coverage_pct(per_frame_max_conf, threshold):
    """% of frames whose strongest detection reaches `threshold`."""
    if not per_frame_max_conf:
        return 0.0
    hit = sum(1 for c in per_frame_max_conf if c is not None and c >= threshold)
    return round(100.0 * hit / len(per_frame_max_conf), 2)


def required_files(old=OLD_WEIGHTS, new=NEW_WEIGHTS, here=HERE):
    files = [old, new]
    files += [here / "videos" / f"{s}.mp4" for s in NO_DRONE_VIDEOS + DRONE_VIDEOS]
    return files


def check(old=OLD_WEIGHTS, new=NEW_WEIGHTS, here=HERE):
    problems = []
    for path in required_files(old, new, here):
        print(f"{'ok     ' if path.exists() else 'MISSING'} {path}")
        if not path.exists():
            problems.append(str(path))
    if not new.exists():
        print("\nNew model weights are not there yet: full training has not "
              "finished (or used a different run name). Do not run the "
              "comparison until start_full_training.py prints its TEST line.")
    return problems


def scan_video(model, path, device):
    """One conf=0.05 pass: every confidence + strongest per frame."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    confs, per_frame_max, times = [], [], []
    results = model.predict(source=str(path), conf=0.05, stream=True,
                            verbose=False, device=device)
    it = iter(results)
    while True:
        t0 = time.perf_counter()
        try:
            r = next(it)
        except StopIteration:
            break
        times.append(time.perf_counter() - t0)
        frame_confs = r.boxes.conf.tolist() if len(r.boxes) else []
        confs.extend(frame_confs)
        per_frame_max.append(max(frame_confs) if frame_confs else None)
    frames = len(per_frame_max)
    return {
        "frames": frames,
        "fps": fps,
        "duration_s": round(frames / fps, 2),
        "mean_ms_per_frame": round(1000 * statistics.mean(times), 1) if times else None,
        "max_conf": round(max(confs), 3) if confs else None,
        "fp_per_minute": fp_per_minute(confs, frames / fps / 60.0),
        "coverage_pct": {str(t): coverage_pct(per_frame_max, t) for t in (0.1, 0.25)},
    }


def render(out):
    lines = ["# Drone model comparison: original vs hard-negative retrain", "",
             f"Generated {out['generated']} on {out['device']}. Same videos, "
             "same conf=0.05 pass, rates derived per threshold (Stage 1 method).",
             "", "## False positives/minute (no-drone videos, lower is better)", "",
             "| video | model | @0.1 | @0.25 | @0.4 | max conf |",
             "|---|---|---|---|---|---|"]
    for stem in NO_DRONE_VIDEOS:
        for label in ("old", "new"):
            v = out["models"][label]["no_drone"][stem]
            fp = v["fp_per_minute"]
            lines.append(f"| {stem}.mp4 | {label} | {fp['0.1']} | {fp['0.25']} "
                         f"| {fp['0.4']} | {v['max_conf']} |")
    lines += ["", "## Drone-video coverage % (higher is better)", "",
              "| video | model | @0.1 | @0.25 |", "|---|---|---|---|"]
    for stem in DRONE_VIDEOS:
        for label in ("old", "new"):
            v = out["models"][label]["drone"][stem]
            cov = v["coverage_pct"]
            lines.append(f"| {stem}.mp4 | {label} | {cov['0.1']} | {cov['0.25']} |")
    lines += ["", "Read together: the retrain only wins if FP/min falls a lot "
              "while drone coverage stays close to the original model's. "
              "Coverage here is detection presence, not tracking identity; "
              "no human ground truth exists for these videos.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-only", action="store_true",
                    help="verify weights/videos exist and exit")
    ap.add_argument("--old", type=Path, default=OLD_WEIGHTS)
    ap.add_argument("--new", type=Path, default=NEW_WEIGHTS)
    args = ap.parse_args(argv)

    problems = check(args.old, args.new)
    if problems:
        sys.exit(2)
    if args.check_only:
        print("\nREADY: both models and all five videos are present.")
        return

    import torch
    from ultralytics import YOLO
    device = 0 if torch.cuda.is_available() else "cpu"
    out = {"generated": time.strftime("%Y-%m-%d %H:%M %Z"),
           "device": torch.cuda.get_device_name(0) if device == 0 else "CPU",
           "models": {}}
    for label, weights in (("old", args.old), ("new", args.new)):
        model = YOLO(str(weights))
        out["models"][label] = {
            "weights": str(weights),
            "no_drone": {s: scan_video(model, HERE / "videos" / f"{s}.mp4", device)
                         for s in NO_DRONE_VIDEOS},
            "drone": {s: scan_video(model, HERE / "videos" / f"{s}.mp4", device)
                      for s in DRONE_VIDEOS},
        }
        for stem in NO_DRONE_VIDEOS:
            fp = out["models"][label]["no_drone"][stem]["fp_per_minute"]["0.1"]
            print(f"{label} {stem}: {fp} FP/min @0.1 "
                  f"(Stage 1 baseline {BASELINE_FP_PER_MIN[stem]})")
    results_dir = HERE / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "model_comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    (results_dir / "model_comparison.md").write_text(render(out))
    print(f"wrote {results_dir / 'model_comparison.md'}")
    print("Paste that file's two tables back in chat and we judge the retrain together.")


if __name__ == "__main__":
    main()
