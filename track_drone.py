"""Detect and track drones in a video; save the annotated video and a per-frame track CSV."""

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="runs/drone/drone_yolo26s_20k/weights/best.pt")
    parser.add_argument("--source", default="videos/drone.mp4")
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--tracker", default="configs/botsort_drone.yaml", help="tracker config YAML")
    parser.add_argument("--show", action="store_true", help="display frames live")
    args = parser.parse_args()

    out_dir = HERE / "runs" / "track"
    model = YOLO(args.model)
    results = model.track(
        source=args.source,
        conf=args.conf,
        tracker=args.tracker,
        persist=True,
        save=True,
        show=args.show,
        stream=True,
        verbose=False,
        project=str(out_dir),
        name="drone",
        exist_ok=True,
    )

    csv_path = out_dir / "drone" / f"{Path(args.source).stem}_tracks.csv"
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
