"""Run YOLO instance segmentation on a video and save the annotated result.

Standalone example, not part of the drone pipeline: it uses the stock COCO
segmentation model on ordinary footage (people, bicycles, cars).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root, for common

from common import (DEFAULT_SEG_MODEL, DEFAULT_SEG_SOURCE, PROJECT_ROOT,
                    require_file, resolve_path, validate_range)

HERE = PROJECT_ROOT


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None,
                        help=f"segmentation weights (default: {DEFAULT_SEG_MODEL.relative_to(HERE)}; "
                             "downloaded by Ultralytics if missing)")
    parser.add_argument("--source", default=None,
                        help=f"input video (default: {DEFAULT_SEG_SOURCE.relative_to(HERE)})")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold, 0-1")
    parser.add_argument("--show", action="store_true", help="display frames live")
    return parser


def parse_args(argv=None):
    """Parse and validate arguments before any heavy model loading."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_range("--conf", args.conf, 0.0, 1.0)
        model_is_default = args.model is None
        args.model = resolve_path(args.model, DEFAULT_SEG_MODEL)
        if not model_is_default:
            require_file(args.model, "model file")
        # A missing default base model is fine: Ultralytics downloads it.
        args.source = require_file(resolve_path(args.source, DEFAULT_SEG_SOURCE), "source video")
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))
    return args


def main(argv=None):
    args = parse_args(argv)

    from ultralytics import YOLO  # heavy import, after validation

    model = YOLO(str(args.model))
    results = model.predict(
        source=str(args.source),
        conf=args.conf,
        save=True,
        show=args.show,
        stream=True,
        project=str(HERE / "runs"),
        name="segment",
        exist_ok=True,
    )

    frames = 0
    for r in results:
        frames += 1
        if r.masks is not None and frames % 50 == 0:
            names = [r.names[int(c)] for c in r.boxes.cls]
            print(f"frame {frames}: {len(names)} masks -> {sorted(set(names))}")
    print(f"Done: {frames} frames. Output saved under {HERE / 'runs' / 'segment'}")


if __name__ == "__main__":
    main()
