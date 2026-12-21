"""Detect and track drones in a video; save the annotated video and a per-frame track CSV."""

import argparse
import csv

from common import (DEFAULT_MODEL, DEFAULT_SOURCE, DEFAULT_TRACKER, PROJECT_ROOT,
                    require_file, resolve_path, validate_range)

HERE = PROJECT_ROOT


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None,
                        help=f"trained weights (default: {DEFAULT_MODEL.relative_to(HERE)})")
    parser.add_argument("--source", default=None,
                        help=f"input video (default: {DEFAULT_SOURCE.relative_to(HERE)})")
    parser.add_argument("--conf", type=float, default=0.1, help="detector confidence threshold, 0-1")
    parser.add_argument("--tracker", default=None,
                        help=f"tracker config YAML (default: {DEFAULT_TRACKER.relative_to(HERE)})")
    parser.add_argument("--show", action="store_true", help="display frames live")
    return parser


def parse_args(argv=None):
    """Parse and validate arguments before any heavy model loading."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_range("--conf", args.conf, 0.0, 1.0)
        args.model = require_file(resolve_path(args.model, DEFAULT_MODEL), "model file")
        args.source = require_file(resolve_path(args.source, DEFAULT_SOURCE), "source video")
        args.tracker = require_file(resolve_path(args.tracker, DEFAULT_TRACKER), "tracker config")
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))
    return args


def main(argv=None):
    args = parse_args(argv)

    from ultralytics import YOLO  # heavy import, after validation

    out_dir = HERE / "runs" / "track"
    model = YOLO(str(args.model))
    results = model.track(
        source=str(args.source),
        conf=args.conf,
        tracker=str(args.tracker),
        persist=True,
        save=True,
        show=args.show,
        stream=True,
        verbose=False,
        project=str(out_dir),
        name="drone",
        exist_ok=True,
    )

    csv_path = out_dir / "drone" / f"{args.source.stem}_tracks.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frames = detected = 0
    ids = set()
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "track_id", "conf", "cx", "cy", "w", "h", "img_w", "img_h"])
        for frame, r in enumerate(results):
            frames += 1
            if len(r.boxes) == 0:
                continue
            detected += 1
            img_h, img_w = r.orig_shape
            track_ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [-1] * len(r.boxes)
            for tid, conf, (cx, cy, bw, bh) in zip(track_ids, r.boxes.conf.tolist(), r.boxes.xywh.tolist()):
                ids.add(tid)
                w.writerow([frame, tid, f"{conf:.3f}", f"{cx:.1f}", f"{cy:.1f}", f"{bw:.1f}", f"{bh:.1f}", img_w, img_h])

    print(f"{frames} frames, drone visible in {detected} ({100 * detected / max(frames, 1):.1f}%), "
          f"{len(ids - {-1})} track IDs")
    print(f"video + CSV saved under {csv_path.parent}")


if __name__ == "__main__":
    main()
