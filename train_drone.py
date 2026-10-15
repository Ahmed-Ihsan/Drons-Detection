"""Fine-tune YOLO26 on the Seraphim drone dataset."""

import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/yolo26s.pt")
    parser.add_argument("--data", default="datasets/seraphim/seraphim.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", default="drone_yolo26s")
    parser.add_argument("--resume", action="store_true", help="resume the run named --name")
    args = parser.parse_args()

    if args.resume:
        YOLO(HERE / "runs" / "drone" / args.name / "weights" / "last.pt").train(resume=True)
        return

    model = YOLO(args.model)
    model.train(
        data=args.data,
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
    best = YOLO(HERE / "runs" / "drone" / args.name / "weights" / "best.pt")
    metrics = best.val(data=args.data, split="test", imgsz=args.imgsz,
                       project=str(HERE / "runs" / "drone"), name=f"{args.name}_test", exist_ok=True)
    print(f"TEST  mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}  "
          f"P={metrics.box.mp:.4f}  R={metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
