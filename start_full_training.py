"""Guarded launcher for the first full drone training run.

Place this file in the project root (next to prepare_training_data.py) and run:

    python start_full_training.py --check-only   # verify everything, train nothing
    python start_full_training.py                # full run (50 epochs, batch 32)
    python start_full_training.py --resume       # resume an interrupted full run

Why this exists instead of one long command:
  * It REFUSES to start the full run until the 3,000 COCO hard negatives are
    actually inside datasets/training/train.txt. Training without them would
    repeat the original model's false-positive problem, so that mistake is
    made impossible here rather than left to memory.
  * It uses a new run name (drone_yolo26s_20k_hn) with exist_ok=False, so the
    original model under runs/drone/drone_yolo26s_20k is never overwritten
    and the two can be compared honestly afterwards.
  * After training it evaluates best.pt on the untouched official test split
    and prints mAP50 / mAP50-95 / precision / recall.
"""
import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAINING = HERE / "datasets" / "training"
NEG_IMAGES = HERE / "datasets" / "hard_negatives" / "images"
NEG_LABELS = HERE / "datasets" / "hard_negatives" / "labels"
EXPECTED_NEGATIVES = 3000
RUN_NAME = "drone_yolo26s_20k_hn"


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text().splitlines() if line.strip())


def check() -> list[str]:
    """Return a list of problems; empty means ready for the full run."""
    problems: list[str] = []

    data_yaml = TRAINING / "data.yaml"
    train_txt = TRAINING / "train.txt"
    if not data_yaml.exists() or not train_txt.exists():
        problems.append(
            "datasets/training/data.yaml or train.txt is missing; "
            "run: python prepare_training_data.py")
        return problems

    neg_images = len(list(NEG_IMAGES.glob("*.jpg"))) if NEG_IMAGES.exists() else 0
    neg_labels = len(list(NEG_LABELS.glob("*.txt"))) if NEG_LABELS.exists() else 0
    train_lines = [ln for ln in train_txt.read_text().splitlines() if ln.strip()]
    neg_in_train = sum(1 for ln in train_lines if "hard_negatives" in ln)

    print(f"train images in train.txt : {len(train_lines)}")
    print(f"  of which hard negatives : {neg_in_train}")
    print(f"val images                : {count_lines(TRAINING / 'val.txt')}")
    print(f"test images               : {count_lines(TRAINING / 'test.txt')}")
    print(f"hard-negative files built : {neg_images} images, {neg_labels} labels")

    if neg_images < EXPECTED_NEGATIVES:
        problems.append(
            f"only {neg_images}/{EXPECTED_NEGATIVES} hard negatives built; "
            "wait for the COCO download, then: python make_hard_negatives.py --count 3000")
    elif neg_in_train < EXPECTED_NEGATIVES:
        problems.append(
            "hard negatives are built but NOT in train.txt yet; "
            "re-run: python prepare_training_data.py")
    if neg_images >= EXPECTED_NEGATIVES and neg_labels < neg_images:
        problems.append(
            f"{neg_images - neg_labels} hard-negative images have no empty label file; "
            "re-run: python make_hard_negatives.py --count 3000")

    run_dir = HERE / "runs" / "drone" / RUN_NAME
    if run_dir.exists():
        problems.append(
            f"run {RUN_NAME} already exists; use --resume to continue it, "
            "or rename it before starting a fresh run")

    free_gb = shutil.disk_usage(HERE).free / 1e9
    print(f"free disk                 : {free_gb:.0f} GB")
    if free_gb < 10:
        problems.append(f"only {free_gb:.0f} GB free disk; training checkpoints need more room")

    try:
        import torch
        if torch.cuda.is_available():
            print(f"GPU                       : {torch.cuda.get_device_name(0)}")
        else:
            problems.append("torch sees no CUDA GPU; do not start the full run on CPU")
    except ImportError:
        problems.append("torch is not installed in this environment")

    return problems


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-only", action="store_true",
                    help="verify data/GPU/disk and exit without training")
    ap.add_argument("--resume", action="store_true",
                    help="resume the interrupted full run from its last.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    if args.resume:
        from ultralytics import YOLO
        last = HERE / "runs" / "drone" / RUN_NAME / "weights" / "last.pt"
        if not last.exists():
            sys.exit(f"error: no checkpoint to resume at {last}")
        YOLO(str(last)).train(resume=True)
        return

    problems = check()
    if problems:
        print("\nNOT READY:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(2)
    print("\nREADY: data, hard negatives, GPU and disk all check out.")
    if args.check_only:
        return

    from ultralytics import YOLO  # heavy import, only when actually training
    model = YOLO("yolo26s.pt")  # clean COCO weights, downloaded if missing
    model.train(
        data=str(TRAINING / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=8,
        patience=15,
        seed=0,
        deterministic=True,
        project=str(HERE / "runs" / "drone"),
        name=RUN_NAME,
        exist_ok=False,
    )

    best = YOLO(str(HERE / "runs" / "drone" / RUN_NAME / "weights" / "best.pt"))
    metrics = best.val(data=str(TRAINING / "data.yaml"), split="test",
                       imgsz=args.imgsz, project=str(HERE / "runs" / "drone"),
                       name=f"{RUN_NAME}_test", exist_ok=True)
    print(f"TEST  mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}  "
          f"P={metrics.box.mp:.4f}  R={metrics.box.mr:.4f}")
    print("Next: measure false positives/minute on the held-out street videos "
          "and compare with the original model's 309/min.")


if __name__ == "__main__":
    main()
