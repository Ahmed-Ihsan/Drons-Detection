"""Fine-tune YOLO26 on the Seraphim drone dataset."""

import argparse

from common import (DEFAULT_BASE_MODEL, DEFAULT_DATA, PROJECT_ROOT, TRAIN_RUN_NAME,
                    require_file, resolve_path, validate_positive)

HERE = PROJECT_ROOT


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None,
                        help=f"base weights to fine-tune (default: {DEFAULT_BASE_MODEL.relative_to(HERE)}; "
                             "downloaded by Ultralytics if missing)")
    parser.add_argument("--data", default=None,
                        help=f"dataset YAML from prepare_dataset.py (default: {DEFAULT_DATA.relative_to(HERE)})")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="batch size (-1 = Ultralytics auto)")
    parser.add_argument("--name", default=TRAIN_RUN_NAME,
                        help=f"run name under runs/drone/ (default: {TRAIN_RUN_NAME}, "
                             "the run the tracking scripts read)")
    parser.add_argument("--resume", action="store_true", help="resume the run named --name")
    return parser


def parse_args(argv=None):
    """Parse and validate arguments before any heavy model loading."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_positive("--epochs", args.epochs)
        validate_positive("--imgsz", args.imgsz)
        if args.batch == 0 or args.batch < -1:
            raise ValueError(f"--batch must be -1 (auto) or a positive integer, got {args.batch}")
        if not args.name or "/" in args.name or "\\" in args.name:
            raise ValueError(f"--name must be a plain run name without path separators, got {args.name!r}")
        model_is_default = args.model is None
        args.model = resolve_path(args.model, DEFAULT_BASE_MODEL)
        if not model_is_default:
            require_file(args.model, "model file")
        # A missing default base model is fine: Ultralytics downloads it.
        if args.resume:
            args.resume_from = require_file(
                HERE / "runs" / "drone" / args.name / "weights" / "last.pt", "resume checkpoint")
        else:
            args.data = require_file(resolve_path(args.data, DEFAULT_DATA), "dataset YAML")
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))
    return args


def main(argv=None):
    args = parse_args(argv)

    from ultralytics import YOLO  # heavy import, after validation

    if args.resume:
        YOLO(str(args.resume_from)).train(resume=True)
        return

    model = YOLO(str(args.model))
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=8,
        patience=15,
        seed=0,
        deterministic=True,
        project=str(HERE / "runs" / "drone"),
        name=args.name,
        exist_ok=True,
    )

    # Final numbers for the paper come from the untouched official test split.
    best = YOLO(str(HERE / "runs" / "drone" / args.name / "weights" / "best.pt"))
    metrics = best.val(data=str(args.data), split="test", imgsz=args.imgsz,
                       project=str(HERE / "runs" / "drone"), name=f"{args.name}_test", exist_ok=True)
    print(f"TEST  mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}  "
          f"P={metrics.box.mp:.4f}  R={metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
