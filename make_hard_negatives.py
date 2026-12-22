"""Build hard-negative background images for drone training from COCO val2017.

COCO has no drone class, so every COCO image is a true negative for a
single-class drone detector. We select images containing the object types
the current model confuses with drones (people, vehicles, birds, aircraft,
kites) and write them with empty YOLO label files, which teaches the model
"these are not drones".

The project's own no-drone videos (person-bicycle-car.mp4, street-traffic.mp4)
are deliberately NOT used here: they stay held out so the false-positives-per
-minute measurement remains honest after training.

Usage:
    python make_hard_negatives.py [--count 3000] [--seed 0]
Downloads val2017.zip (~1 GB) and annotations into datasets/coco/ on first run.
Output: datasets/hard_negatives/images/*.jpg + labels/*.txt (empty).
"""
import argparse
import json
import random
import shutil
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
COCO_DIR = HERE / "datasets" / "coco"
OUT_DIR = HERE / "datasets" / "hard_negatives"
IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"
ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

# Categories the baseline model was seen firing on, plus sky confusers.
HARD_CATEGORIES = [
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "bird", "airplane", "kite", "traffic light",
]


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"already have {dest.name}")
        return dest
    print(f"downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def select_images(annotations: dict, count: int, seed: int) -> list[dict]:
    """Pick up to `count` images, balanced across hard categories."""
    cat_name = {c["id"]: c["name"] for c in annotations["categories"]}
    images = {im["id"]: im for im in annotations["images"]}
    by_category: dict[str, list[int]] = defaultdict(list)
    seen: dict[int, set[str]] = defaultdict(set)
    for ann in annotations["annotations"]:
        name = cat_name.get(ann["category_id"])
        if name in HARD_CATEGORIES:
            seen[ann["image_id"]].add(name)
    for image_id, names in seen.items():
        for name in names:
            by_category[name].append(image_id)

    rng = random.Random(seed)
    for ids in by_category.values():
        rng.shuffle(ids)

    chosen: list[int] = []
    chosen_set: set[int] = set()
    # Round-robin across categories so rare ones (bird, airplane, kite)
    # are not crowded out by person/car.
    while len(chosen) < count:
        progressed = False
        for name in HARD_CATEGORIES:
            ids = by_category.get(name, [])
            while ids and ids[-1] in chosen_set:
                ids.pop()
            if not ids:
                continue
            image_id = ids.pop()
            chosen.append(image_id)
            chosen_set.add(image_id)
            progressed = True
            if len(chosen) >= count:
                break
        if not progressed:
            break

    result = []
    for image_id in chosen:
        im = dict(images[image_id])
        im["_hard_categories"] = sorted(seen[image_id])
        result.append(im)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ann_zip = download(ANN_URL, COCO_DIR / "annotations_trainval2017.zip")
    ann_path = COCO_DIR / "annotations" / "instances_val2017.json"
    if not ann_path.exists():
        with zipfile.ZipFile(ann_zip) as z:
            z.extract("annotations/instances_val2017.json", COCO_DIR)
    annotations = json.loads(ann_path.read_text())

    selected = select_images(annotations, args.count, args.seed)
    print(f"selected {len(selected)} hard-negative images")
    print("category coverage:", dict(Counter(
        c for im in selected for c in im["_hard_categories"])))

    images_zip = download(IMAGES_URL, COCO_DIR / "val2017.zip")
    wanted = {f"val2017/{im['file_name']}": im for im in selected}
    img_out = OUT_DIR / "images"
    lbl_out = OUT_DIR / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    written = 0
    with zipfile.ZipFile(images_zip) as z:
        for member, im in wanted.items():
            dest = img_out / f"coco_{im['file_name']}"
            if not dest.exists():
                with z.open(member) as src, open(dest, "wb") as f:
                    shutil.copyfileobj(src, f)
            # Empty label file = background image, no drones here.
            (lbl_out / f"coco_{Path(im['file_name']).stem}.txt").touch()
            written += 1
    print(f"wrote {written} images + empty labels to {OUT_DIR}")


if __name__ == "__main__":
    main()
