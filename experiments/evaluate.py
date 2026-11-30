"""End-to-end evaluation: runs the full run.py pipeline on SVHN test photos.

Compares each reading with the true house number from boxes_test.json and
reports sequence accuracy (the whole number must be exactly right). Also
reports proposal recall: the share of labeled digits that got at least one
proposal box (IoU >= 0.5) before classification, after each proposal stage.

Run from the project root:
    python -m experiments.evaluate --n 200 --tag baseline
Quick proposal-only check of MSER settings (no classification, much faster):
    python -m experiments.evaluate --n 200 --recall-only --delta 3 --min-area 15 --channels hsv
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np

import run
from preprocess.preprocess import iou
from tools import mser_boxes, proposal_channels, filter_boxes, dedupe, window_boxes, estimate_noise, denoise, fix_lighting

TEST_DIR = os.path.join("data", "test")
LABELS_PATH = os.path.join("data", "processed", "boxes_test.json")
OUT_DIR = os.path.join("experiments", "results")


def pick_images(labels, n, seed):
    """Picks a fixed random sample of test images, the same every run.

    Args:
        labels (dict): image name -> list of digit boxes.
        n (int): number of images.
        seed (int): random seed.

    Returns:
        list: image names, in numeric order.
    """
    names = sorted(labels, key=lambda name: int(name.split(".")[0]))
    rng = np.random.RandomState(seed)
    picked = rng.choice(len(names), size=min(n, len(names)), replace=False)
    return [names[i] for i in sorted(picked)]


def proposal_hits(image, digits, scale, min_iou=0.5):
    """Counts labeled digits covered by a proposal after each proposal stage (upright image).

    Args:
        image (numpy.array): image already resized by limit_size.
        digits (list): labeled digit boxes in original image coordinates.
        scale (float): resized size / original size, to move labels onto the image.
        min_iou (float): overlap needed for a digit to count as found.

    Returns:
        dict: stage name -> number of digits found at that stage.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clean = denoise(image, estimate_noise(gray))
    lit = fix_lighting(clean)

    stages = {}
    stages["mser"] = mser_boxes(proposal_channels(lit, run.MSER_CHANNELS),
                                min_area=run.MSER_MIN_AREA, delta=run.MSER_DELTA)
    stages["filter"] = filter_boxes(stages["mser"], image.shape)
    stages["dedupe"] = dedupe(stages["filter"])
    stages["windows"] = [w for b in stages["dedupe"] for w in window_boxes(b, image.shape)]

    targets = [{k: int(round(d[k] * scale)) for k in ["left", "top", "width", "height"]} for d in digits]
    return {name: sum(1 for t in targets if any(iou(t, b) >= min_iou for b in boxes))
            for name, boxes in stages.items()}


def error_type(truth, predicted):
    """Short description of how a reading went wrong."""
    if predicted == truth:
        return "correct"
    if predicted == "":
        return "nothing found"
    if len(predicted) > len(truth):
        return "extra digits"
    if len(predicted) < len(truth):
        return "missing digits"
    return "wrong digits"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200, help="number of test photos")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=run.MODEL, choices=["a", "b"])
    parser.add_argument("--tag", default="baseline", help="name for this run's CSV, e.g. baseline")
    parser.add_argument("--recall-only", action="store_true", help="only measure proposal recall")
    parser.add_argument("--delta", type=int, default=run.MSER_DELTA)
    parser.add_argument("--min-area", type=int, default=run.MSER_MIN_AREA)
    parser.add_argument("--channels", default=run.MSER_CHANNELS, choices=["gray", "hsv", "bgr"])
    parser.add_argument("--min-score", type=float, default=run.MIN_SCORE)
    parser.add_argument("--line-score", type=float, default=run.LINE_SCORE)
    args = parser.parse_args()

    run.MIN_SCORE, run.LINE_SCORE = args.min_score, args.line_score

    # The same settings are used for proposal recall and for the full pipeline
    run.MSER_DELTA, run.MSER_MIN_AREA, run.MSER_CHANNELS = args.delta, args.min_area, args.channels
    print("MSER settings: delta {}, min_area {}, channels {}".format(args.delta, args.min_area, args.channels))

    run.SAVE_DEBUG = False
    with open(LABELS_PATH) as f:
        labels = json.load(f)
    names = pick_images(labels, args.n, args.seed)
    model = run.load_model(args.model)

    rows = []
    total_digits = 0
    found = {"mser": 0, "filter": 0, "dedupe": 0, "windows": 0}
    for name in names:
        truth = "".join(str(box["label"]) for box in labels[name])
        original = cv2.imread(os.path.join(TEST_DIR, name))
        image = run.limit_size(original)

        hits = proposal_hits(image, labels[name], image.shape[1] / float(original.shape[1]))
        total_digits += len(labels[name])
        for stage in found:
            found[stage] += hits[stage]
        if args.recall_only:
            continue

        start = time.time()
        predicted, _, _ = run.detect(model, image, args.model, name)
        seconds = time.time() - start

        rows.append([name, truth, predicted, error_type(truth, predicted), round(seconds, 2)])

    print("proposal recall ({} digits, IoU >= 0.5, upright):".format(total_digits))
    for stage in ["mser", "filter", "dedupe", "windows"]:
        print("  after {}: {:.3f}".format(stage, found[stage] / float(total_digits)))
    if args.recall_only:
        raise SystemExit

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "pipeline_{}.csv".format(args.tag))
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "truth", "predicted", "result", "seconds"])
        writer.writerows(rows)

    results = [r[3] for r in rows]
    times = [r[4] for r in rows]
    print("images:", len(rows))
    print("sequence accuracy: {:.3f}".format(results.count("correct") / float(len(rows))))
    for kind in ["nothing found", "missing digits", "extra digits", "wrong digits"]:
        print("  {}: {}".format(kind, results.count(kind)))
    print("average time: {:.2f} s per image".format(np.mean(times)))
    print("saved", out_path)