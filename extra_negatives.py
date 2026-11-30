"""Builds a second training set with two extra kinds of background (class 10) crops.

1. Partial-digit negatives: squares centered next to a digit, not on it
   (half a digit, the gap between digits). The pipeline's split windows look
   like this, and the first model read many of them as 1.
2. Hard negatives: boxes the current pipeline confidently calls a digit on
   training photos where no digit is labeled (letters, stickers, edges).

Only training-split photos feed train.npz and only validation-split photos
feed val.npz, using the same image split as before. test.npz is copied
unchanged so crop accuracy stays comparable.

Run from the project root (uses the current weights in run.py):
    python -m preprocess.extra_negatives --max-images 8000
"""
import argparse
import json
import os
import shutil

import cv2
import numpy as np

import run
from preprocess.preprocess import crop_digit, check_overlap, split_by_image
from tools import mser_boxes, filter_boxes, dedupe, window_boxes, limit_size, estimate_noise, denoise, fix_lighting

TRAIN_DIR = os.path.join("data", "train")
PROCESSED_DIR = os.path.join("data", "processed")
OUT_DIR = os.path.join("data", "processed_hn")
LABELS_PATH = os.path.join(PROCESSED_DIR, "boxes_train.json")
DEBUG_DIR = os.path.join("output", "debug")


def covers_digit(box, digits, limit=0.3):
    """True if a crop of this box would show much of a labeled digit.

    Checks the area crop_digit really cuts (a square with a 15% margin), both
    ways: share of a digit inside the crop, and share of the crop on a digit.
    """
    side = max(box["width"], box["height"]) * 1.15
    cx, cy = box["left"] + box["width"] / 2.0, box["top"] + box["height"] / 2.0
    area = {"left": cx - side / 2, "top": cy - side / 2, "width": side, "height": side}
    return any(check_overlap(area, d) >= limit or check_overlap(d, area) >= limit for d in digits)


def sample_partial_negatives(image, digits, per_digit=1):
    """Squares centered beside a digit, so the crop center holds no whole digit.

    The square is the digit's size, shifted sideways by 0.6-1.0 digit widths or
    up/down by 0.45-0.65 digit heights. Shifts that land on a neighboring
    digit's center are skipped, since that crop would be a real digit.

    Args:
        image (numpy.array): color BGR uint8 image.
        digits (list): labeled digit boxes in this image.
        per_digit (int): negatives to make per digit.

    Returns:
        list: 32x32 crops.
    """
    crops = []
    for d in digits:
        for _ in range(per_digit):
            cx, cy = d["left"] + d["width"] / 2.0, d["top"] + d["height"] / 2.0
            if np.random.rand() < 0.7:
                cx += np.random.choice([-1, 1]) * np.random.uniform(0.6, 1.0) * d["width"]
            else:
                cy += np.random.choice([-1, 1]) * np.random.uniform(0.45, 0.65) * d["height"]

            near_center = any(abs(cx - (o["left"] + o["width"] / 2.0)) < 0.45 * o["height"]
                              and abs(cy - (o["top"] + o["height"] / 2.0)) < 0.5 * o["height"]
                              for o in digits)
            if near_center:
                continue

            box = {"left": int(round(cx - d["width"] / 2.0)), "top": int(round(cy - d["height"] / 2.0)),
                   "width": d["width"], "height": d["height"]}
            crops.append(crop_digit(image, box))
    return crops


def collect_hard_negatives(model, image, digits, max_per_image=2):
    """Boxes the current pipeline calls a digit with confidence, where no digit is labeled.

    Runs the upright proposal and classification steps of run.py on the photo.

    Args:
        model (nn.Module): current classifier.
        image (numpy.array): color BGR uint8 image (original size).
        digits (list): labeled digit boxes, in original coordinates.
        max_per_image (int): most negatives kept per photo (the most confident ones).

    Returns:
        list: 32x32 crops from the original image.
    """
    small = limit_size(image)
    scale = image.shape[1] / float(small.shape[1])  # pipeline coordinates -> original

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    clean = denoise(small, estimate_noise(gray))
    proposal_gray = cv2.cvtColor(fix_lighting(clean), cv2.COLOR_BGR2GRAY)

    boxes = dedupe(filter_boxes(mser_boxes(proposal_gray), small.shape))
    boxes = [w for b in boxes for w in window_boxes(b, small.shape)]
    labels, scores = run.classify_boxes(model, clean, boxes, "a")

    found = []
    for box, label, score in zip(boxes, labels, scores):
        if label == run.BACKGROUND or score < run.MIN_SCORE:
            continue
        original = {k: int(round(v * scale)) for k, v in box.items()}
        if not covers_digit(original, digits):
            found.append((score, original))

    found.sort(key=lambda f: -f[0])
    return [crop_digit(image, box) for _, box in found[:max_per_image]]


def add_crops(npz_path, crops, out_path):
    """Appends crops as class 10 to an existing .npz file and saves the result."""
    data = np.load(npz_path)
    X, y = data["X"], data["y"]
    if crops:
        X = np.concatenate([X, np.array(crops, dtype=np.uint8)])
        y = np.concatenate([y, np.full(len(crops), 10, dtype=y.dtype)])
    np.savez_compressed(out_path, X=X, y=y)
    print(os.path.basename(out_path), X.shape, np.bincount(y))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=8000,
                        help="training photos scanned for hard negatives (all photos get partial negatives)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)
    run.SAVE_DEBUG = False
    model = run.load_model("a")

    with open(LABELS_PATH) as f:
        labels = json.load(f)
    names = sorted(labels, key=lambda n: int(n.split(".")[0]))
    train_mask, val_mask = split_by_image(names)  # same image split as train.npz / val.npz
    is_val = dict(zip(names, val_mask))

    # Same random photos every run for the (slower) hard-negative scan
    scan = set(np.random.RandomState(args.seed).choice(names, size=min(args.max_images, len(names)), replace=False))

    new = {"train": {"partial": [], "hard": []}, "val": {"partial": [], "hard": []}}
    for count, name in enumerate(names, 1):
        image = cv2.imread(os.path.join(TRAIN_DIR, name))
        split = "val" if is_val[name] else "train"
        new[split]["partial"].extend(sample_partial_negatives(image, labels[name]))
        if name in scan:
            new[split]["hard"].extend(collect_hard_negatives(model, image, labels[name]))
        if count % 2000 == 0:
            print("processed", count, "of", len(names), "photos")

    for split in ["train", "val"]:
        print(split, "partial:", len(new[split]["partial"]), "hard:", len(new[split]["hard"]))

    os.makedirs(OUT_DIR, exist_ok=True)
    for split in ["train", "val"]:
        add_crops(os.path.join(PROCESSED_DIR, split + ".npz"),
                  new[split]["partial"] + new[split]["hard"],
                  os.path.join(OUT_DIR, split + ".npz"))
    shutil.copy(os.path.join(PROCESSED_DIR, "test.npz"), os.path.join(OUT_DIR, "test.npz"))
    print("test.npz copied unchanged")

    # Preview: 20 partial (top row) and 20 hard (bottom row) training negatives
    rows = []
    for kind in ["partial", "hard"]:
        crops = new["train"][kind][:20]
        crops += [np.zeros((32, 32, 3), np.uint8)] * (20 - len(crops))
        rows.append(np.hstack(crops))
    preview = cv2.resize(np.vstack(rows), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    os.makedirs(DEBUG_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(DEBUG_DIR, "extra_negatives_preview.png"), preview)
    print("saved", os.path.join(DEBUG_DIR, "extra_negatives_preview.png"), "and", OUT_DIR)