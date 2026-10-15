"""Run YOLO instance segmentation on a video and save the annotated result."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/yolo26s-seg.pt")
    parser.add_argument("--source", default="videos/person-bicycle-car.mp4")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--show", action="store_true", help="display frames live")
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        save=True,
        show=args.show,
        stream=True,
        project=str(Path(__file__).parent / "runs"),
        name="segment",
        exist_ok=True,
    )

    frames = 0
    for r in results:
        frames += 1
        if r.masks is not None and frames % 50 == 0:
            names = [r.names[int(c)] for c in r.boxes.cls]
            print(f"frame {frames}: {len(names)} masks -> {sorted(set(names))}")
    print(f"Done: {frames} frames. Output saved under runs/segment/")


if __name__ == "__main__":
    main()
