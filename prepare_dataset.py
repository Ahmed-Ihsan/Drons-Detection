"""Unpack the downloaded Seraphim image zips and write train/val/test lists + data YAML.

Works with a partial download: only images that are present (and have labels) are used,
so it can be re-run as more train batches finish downloading.
"""

import random
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent / "datasets" / "seraphim"
VAL_FRACTION = 0.05  # held out from train; the official test split is kept for final evaluation
SEED = 0


def unpack(zip_path: Path, dest: Path):
    marker = dest / f".unpacked_{zip_path.stem}"
    if marker.exists():
        return
    try:
        with zipfile.ZipFile(zip_path) as z:
            print(f"unpacking {zip_path.name} ...")
            z.extractall(dest)
        marker.touch()
    except zipfile.BadZipFile:
        print(f"skipping {zip_path.name} (incomplete download)")


def labelled_images(split: str):
    images = sorted((ROOT / split / "images").glob("*.jpg"))
    return [p for p in images if (ROOT / split / "labels" / f"{p.stem}.txt").exists()]


def main():
    for z in sorted((ROOT / "zips").glob("*_images_*.zip")):
        split = z.name.split("_")[0]  # "train" or "test"
        unpack(z, ROOT / split / "images")

    train = labelled_images("train")
    test = labelled_images("test")
    random.Random(SEED).shuffle(train)
    n_val = max(1, int(len(train) * VAL_FRACTION)) if train else 0
    val, train = train[:n_val], train[n_val:]

    for name, items in (("train", train), ("val", val), ("test", test)):
        (ROOT / f"{name}.txt").write_text("".join(f"{p}\n" for p in items))
        print(f"{name}: {len(items)} images")

    (ROOT / "seraphim.yaml").write_text(
        f"path: {ROOT}\n"
        "train: train.txt\n"
        "val: val.txt\n"
        "test: test.txt\n"
        "names:\n"
        "  0: drone\n"
    )
    print(f"wrote {ROOT / 'seraphim.yaml'}")


if __name__ == "__main__":
    main()
