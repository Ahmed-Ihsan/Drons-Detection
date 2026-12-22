"""Assemble the first training set: Seraphim batch_001 + COCO hard negatives.

Expects (downloaded earlier):
  datasets/seraphim-hf/train/images/batch_001.zip
  datasets/seraphim-hf/train/labels/*.zip
  datasets/seraphim-hf/test/images/batch_001.zip
  datasets/seraphim-hf/test/labels/*.zip
  datasets/hard_negatives/{images,labels}   (from make_hard_negatives.py)

Writes:
  datasets/training/train.txt   (<=20k drone images + all hard negatives)
  datasets/training/val.txt     (1k drone images held out from train)
  datasets/training/test.txt    (official Seraphim test split)
  datasets/training/data.yaml
"""
import argparse
import random
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF = HERE / "datasets" / "seraphim-hf"
EXTRACT = HERE / "datasets" / "seraphim"
NEG = HERE / "datasets" / "hard_negatives"
OUT = HERE / "datasets" / "training"


def unzip_all(src_dir: Path, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / ".done"
    if marker.exists():
        return 0
    n = 0
    for z in sorted(src_dir.glob("*.zip")):
        print(f"extracting {z.name} -> {dest}")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)
            n += len(zf.namelist())
    marker.touch()
    return n


def labelled(images_dir: Path, labels_dir: Path) -> list[Path]:
    return [p for p in sorted(images_dir.rglob("*.jpg"))
            if (labels_dir / f"{p.stem}.txt").exists() or
               list(labels_dir.rglob(f"{p.stem}.txt"))]


def find_labels_dir(split: str) -> Path:
    return EXTRACT / split / "labels"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-count", type=int, default=20000)
    ap.add_argument("--val-count", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    for split in ("train", "test"):
        unzip_all(HF / split / "images", EXTRACT / split / "images")
        unzip_all(HF / split / "labels", EXTRACT / split / "labels")

    # Labels may extract into nested folders; index them by stem and make
    # sure a label sits next to the expected images/labels layout YOLO uses:
    # YOLO derives label path by replacing /images/ with /labels/.
    # YOLO finds a label by replacing the /images/ path segment with
    # /labels/, so mirror every label to that exact location regardless of
    # how the zips nested their folders.
    for split in ("train", "test"):
        labels_dir = find_labels_dir(split)
        flat = {p.stem: p for p in labels_dir.rglob("*.txt")}
        for img in (EXTRACT / split / "images").rglob("*.jpg"):
            src = flat.get(img.stem)
            if src is None:
                continue
            parts = list(img.parts)
            idx = len(parts) - 1 - parts[::-1].index("images")
            parts[idx] = "labels"
            target = Path(*parts).with_suffix(".txt")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(src.read_bytes())

    train_imgs = labelled(EXTRACT / "train" / "images", find_labels_dir("train"))
    test_imgs = labelled(EXTRACT / "test" / "images", find_labels_dir("test"))
    print(f"seraphim train labelled: {len(train_imgs)}")
    print(f"seraphim test labelled:  {len(test_imgs)}")
    if not train_imgs:
        raise SystemExit("error: no labelled train images; check the download")

    rng = random.Random(args.seed)
    rng.shuffle(train_imgs)
    val = train_imgs[:args.val_count]
    train = train_imgs[args.val_count:args.val_count + args.train_count]

    negatives = sorted((NEG / "images").glob("*.jpg")) if NEG.exists() else []
    print(f"hard negatives: {len(negatives)}")
    if not negatives:
        print("warning: no hard negatives found; run make_hard_negatives.py first")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train.txt").write_text("".join(f"{p}\n" for p in train + negatives))
    (OUT / "val.txt").write_text("".join(f"{p}\n" for p in val))
    (OUT / "test.txt").write_text("".join(f"{p}\n" for p in test_imgs))
    (OUT / "data.yaml").write_text(
        f"path: {OUT}\n"
        "train: train.txt\nval: val.txt\ntest: test.txt\n"
        "names:\n  0: drone\n")
    print(f"train: {len(train)} drone + {len(negatives)} negatives "
          f"= {len(train) + len(negatives)}")
    print(f"val: {len(val)}   test: {len(test_imgs)}")
    print(f"wrote {OUT / 'data.yaml'}")


if __name__ == "__main__":
    main()
