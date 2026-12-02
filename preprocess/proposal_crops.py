"""Training crops cut from the pipeline's own MSER proposals, labeled by IoU with digitStruct

    python -m preprocess.proposal_crops --workers 4

    Example for Kaggle run:
    python -m preprocess.proposal_crops --train-dir /kaggle/input/svhn/train --processed-dir /kaggle/input/svhn/processed
"""
import argparse
import json
import os
import shutil
from multiprocessing import Pool

import cv2
import numpy as np

import run
from tools import limit_size
from preprocess.preprocess import crop_digit, iou, split_by_image
from preprocess.directories import TRAIN_DIR, PROCESSED_DIR, DEBUG_DIR

# I/O directories
OUT_DIR = os.path.join("data", "processed_rcnn")

POS_IOU = 0.5     # proposal is that digit (R-CNN / Fast R-CNN)
NEG_IOU = 0.4     # below this with every digit it can be background; 0.4-0.5 is ignored

PIECE_SIZE = (0.3, 0.6)  # a background piece is this share of the digit size (smaller: blank, larger: whole digit)
CENTER = 0.25     # a positive's center is within this share of the digit width from its center
PER_DIGIT = 1     # new positives and negatives kept per labeled digit

labels = {}
image_dir = TRAIN_DIR


def _square(b):
    """The square crop_digit actually cuts for a box (longer side + 15% margin)."""
    side = max(b["width"], b["height"]) * 1.15
    cx, cy = b["left"] + b["width"] / 2.0, b["top"] + b["height"] / 2.0
    return {"left": cx - side / 2, "top": cy - side / 2, "width": side, "height": side}


def _inside(x, y, b):
    return b["left"] <= x <= b["left"] + b["width"] and b["top"] <= y <= b["top"] + b["height"]


def label_proposals(name):
    """Pipeline proposals of one training photo, cut like run.py cuts them and labeled.

    Positive: IoU >= POS_IOU with a digit box and centered on that digit, labeled as it.

    Negative: compared as the squares of crop_digit cuts (what the CNN sees), IoU < NEG_IOU
    with every digit and a piece of one (centered on a digit, 30-60% of its size): half a
    digit, a loop, a stroke. Everything else is skipped, since SVHN leaves other digits
    in the photo unlabeled.

    """
    original = cv2.imread(os.path.join(image_dir, name))
    image = limit_size(original)
    scale = image.shape[1] / float(original.shape[1])
    digits = [{k: d[k] * scale for k in ["left", "top", "width", "height"]} for d in labels[name]]
    squares = [_square(d) for d in digits]
    clean, stages = run.propose(image)

    pos, neg = [], []
    for box in stages["windows"]:
        scores = [iou(box, d) for d in digits]
        best = int(np.argmax(scores))
        d = digits[best]
        off = abs(box["left"] + box["width"] / 2.0 - d["left"] - d["width"] / 2.0)
        if scores[best] >= POS_IOU and off < CENTER * d["width"]:
            pos.append((box, int(labels[name][best]["label"])))
            continue

        sq = _square(box)
        if max(iou(sq, dsq) for dsq in squares) < NEG_IOU:
            cx, cy = sq["left"] + sq["width"] / 2, sq["top"] + sq["height"] / 2
            if any(_inside(cx, cy, d) and PIECE_SIZE[0] <= sq["width"] / dsq["width"] < PIECE_SIZE[1]
                   for d, dsq in zip(digits, squares)):
                neg.append((box, 10))

    rng = np.random.RandomState(int(name.split(".")[0]))  # same picks every run
    keep = []
    for group in (pos, neg):
        n = min(len(group), PER_DIGIT * len(digits))
        keep += [group[i] for i in rng.choice(len(group), n, replace=False)]

    crops = [crop_digit(clean, box) for box, _ in keep]
    return name, crops, [label for _, label in keep]


def _init(labels_path, train_dir):
    global labels, image_dir
    with open(labels_path) as f:
        labels = json.load(f)
    image_dir = train_dir


def add_crops(npz_path, crops, y_new, out_path):
    data = np.load(npz_path)
    X = np.concatenate([data["X"], np.array(crops, dtype=np.uint8).reshape(-1, 32, 32, 3)])
    y = np.concatenate([data["y"], np.array(y_new, dtype=data["y"].dtype)])
    np.savez_compressed(out_path, X=X, y=y)
    print(os.path.basename(out_path), X.shape, np.bincount(y))


def save_preview(crops, y, filename, n=20):
    """Positive crops (top row) and negative crops (bottom row), with label and center mark."""
    rows = []
    for want_bg in (False, True):
        row = [(c, label) for c, label in zip(crops, y) if (label == 10) == want_bg][:n]
        row += [(np.zeros((32, 32, 3), np.uint8), -1)] * (n - len(row))
        tiles = []
        for crop, label in row:
            tile = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
            if label >= 0:
                cv2.drawMarker(tile, (64, 64), (0, 0, 255), cv2.MARKER_CROSS, 10, 1)
                cv2.putText(tile, "bg" if label == 10 else str(label), (4, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    os.makedirs(DEBUG_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(DEBUG_DIR, filename), np.vstack(rows))

def main(args):
    workers, max_images = args.workers, args.max_images
    train_dir, processed_dir, out_dir = args.train_dir, args.processed_dir, args.out_dir
 
    labels_path = os.path.join(processed_dir, "boxes_train.json")
    _init(labels_path, train_dir)
    names = sorted(labels, key=lambda n: int(n.split(".")[0]))
    _, val_mask = split_by_image(names)  # same image split as train.npz / val.npz
    is_val = dict(zip(names, val_mask))
    if max_images:
        names = names[:max_images]
 
    new = {"train": ([], []), "val": ([], [])}
    with Pool(workers, initializer=_init, initargs=(labels_path, train_dir)) as pool:
        for count, (name, crops, y) in enumerate(pool.imap(label_proposals, names, chunksize=32), 1):
            split = "val" if is_val[name] else "train"
            new[split][0].extend(crops)
            new[split][1].extend(y)
 
            if count % 2000 == 0:
                print("processed", count, "of", len(names), "photos")
 
    for split in ["train", "val"]:
        y = np.array(new[split][1])
        print(split, "new positives:", int((y != 10).sum()), "new negatives:", int((y == 10).sum()))
 
    os.makedirs(out_dir, exist_ok=True)
    for split in ["train", "val"]:
        add_crops(os.path.join(processed_dir, split + ".npz"), new[split][0], new[split][1],
                  os.path.join(out_dir, split + ".npz"))
 
    # dont change test
    shutil.copy(os.path.join(processed_dir, "test.npz"), os.path.join(out_dir, "test.npz"))
    print("test.npz copied unchanged")
 
    save_preview(new["train"][0], new["train"][1], "proposal_crops_preview.png")
    print("saved", os.path.join(DEBUG_DIR, "proposal_crops_preview.png"), "and", out_dir)
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=0, help="0 = all training photos")
    parser.add_argument("--train-dir", default=TRAIN_DIR)
    parser.add_argument("--processed-dir", default=PROCESSED_DIR, help="has boxes_train.json and train/val/test.npz")
    parser.add_argument("--out-dir", default=OUT_DIR)
    main(parser.parse_args())
