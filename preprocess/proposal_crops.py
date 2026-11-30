"""Training crops cut from the pipeline's own MSER proposals, labeled by IoU with digitStruct

    python -m preprocess.proposal_crops --workers 4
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
from preprocess.preprocess import crop_digit, iou, check_overlap, split_by_image
from preprocess.directories import TRAIN_DIR, PROCESSED_DIR, DEBUG_DIR

# I/O directories
OUT_DIR = os.path.join("data", "processed_rcnn")

POS_IOU = 0.5  # proposal is that digit (R-CNN / Fast R-CNN)
NEG_IOU = 0.4  # below this with every digit it can be background; 0.4-0.5 is ignored
PER_DIGIT = 1  # new positives and negatives kept per labeled digit

labels = {}
image_dir = TRAIN_DIR


def label_proposals(name):
    """Pipeline proposals of one training photo, cut like run.py cuts them and labeled.

    Positive: IoU >= POS_IOU with a digit, labeled as that digit.
    Negative: IoU < NEG_IOU with every digit, but on a digit (half a digit, a loop, a stroke)
    or around one (digit + shadow, two digits). Proposals away from all digits are skipped,
    since SVHN leaves other digits in the photo unlabeled.
    """
    original = cv2.imread(os.path.join(image_dir, name))
    image = limit_size(original)
    scale = image.shape[1] / float(original.shape[1])
    digits = [{k: d[k] * scale for k in ["left", "top", "width", "height"]} for d in labels[name]]
    clean, stages = run.propose(image)

    pos, neg = [], []
    for box in stages["windows"]:
        scores = [iou(box, d) for d in digits]
        best = int(np.argmax(scores))
        if scores[best] >= POS_IOU:
            pos.append((box, int(labels[name][best]["label"])))
        elif scores[best] < NEG_IOU:
            on_digit = max(check_overlap(d, box) for d in digits) >= 0.5
            around_digit = max(check_overlap(box, d) for d in digits) >= 0.5
            if on_digit or around_digit:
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
    """Positive crops (top row) and negative crops (bottom row)."""
    rows = []
    for want_bg in (False, True):
        row = [c for c, label in zip(crops, y) if (label == 10) == want_bg][:n]
        row += [np.zeros((32, 32, 3), np.uint8)] * (n - len(row))
        rows.append(np.hstack(row))
    preview = cv2.resize(np.vstack(rows), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    os.makedirs(DEBUG_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(DEBUG_DIR, filename), preview)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=0, help="0 = all training photos")
    parser.add_argument("--train-dir", default=TRAIN_DIR)
    parser.add_argument("--processed-dir", default=PROCESSED_DIR, help="has boxes_train.json and train/val/test.npz")
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args()

    labels_path = os.path.join(args.processed_dir, "boxes_train.json")
    _init(labels_path, args.train_dir)
    names = sorted(labels, key=lambda n: int(n.split(".")[0]))
    _, val_mask = split_by_image(names)  # same image split as train.npz / val.npz
    is_val = dict(zip(names, val_mask))
    if args.max_images:
        names = names[:args.max_images]

    new = {"train": ([], []), "val": ([], [])}
    with Pool(args.workers, initializer=_init, initargs=(labels_path, args.train_dir)) as pool:
        for count, (name, crops, y) in enumerate(pool.imap(label_proposals, names, chunksize=32), 1):
            split = "val" if is_val[name] else "train"
            new[split][0].extend(crops)
            new[split][1].extend(y)
            if count % 2000 == 0:
                print("processed", count, "of", len(names), "photos")

    for split in ["train", "val"]:
        y = np.array(new[split][1])
        print(split, "new positives:", int((y != 10).sum()), "new negatives:", int((y == 10).sum()))

    os.makedirs(args.out_dir, exist_ok=True)
    for split in ["train", "val"]:
        add_crops(os.path.join(args.processed_dir, split + ".npz"), new[split][0], new[split][1],
                  os.path.join(args.out_dir, split + ".npz"))
    shutil.copy(os.path.join(args.processed_dir, "test.npz"), os.path.join(args.out_dir, "test.npz"))
    print("test.npz copied unchanged")

    save_preview(new["train"][0], new["train"][1], "proposal_crops_preview.png")
    print("saved", os.path.join(DEBUG_DIR, "proposal_crops_preview.png"), "and", args.out_dir)