"""End-to-end evaluation of run.py on SVHN test photos: sequence accuracy and proposal recall

    python -m experiments.evaluate --n 200 --tag baseline
    python -m experiments.evaluate --n 200 --recall-only --delta 3 --channels hsv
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

# I/O directories
TEST_DIR = os.path.join("data", "test")
LABELS_PATH = os.path.join("data", "processed", "boxes_test.json")
OUT_DIR = os.path.join("experiments", "results")

STAGES = ["mser", "filter", "dedupe", "windows"]


def pick_images(labels, n, seed):
    """Same random sample of test images every run, in numeric order."""
    names = sorted(labels, key=lambda name: int(name.split(".")[0]))
    picked = np.random.RandomState(seed).choice(len(names), size=min(n, len(names)), replace=False)
    return [names[i] for i in sorted(picked)]


def proposal_hits(image, digits, scale, min_iou=0.5):
    """Labeled digits covered by a proposal (IoU >= min_iou) after each proposal stage."""
    _, stages = run.propose(image)
    targets = [{k: int(round(d[k] * scale)) for k in ["left", "top", "width", "height"]} for d in digits]
    return {s: sum(1 for t in targets if any(iou(t, b) >= min_iou for b in stages[s])) for s in STAGES}


def error_type(truth, predicted):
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
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=run.MODEL, choices=["a", "b"])
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--recall-only", action="store_true")
    parser.add_argument("--delta", type=int, default=run.MSER_DELTA)
    parser.add_argument("--min-area", type=int, default=run.MSER_MIN_AREA)
    parser.add_argument("--channels", default=run.MSER_CHANNELS, choices=["gray", "hsv", "bgr"])
    parser.add_argument("--min-score", type=float, default=run.MIN_SCORE)
    parser.add_argument("--line-score", type=float, default=run.LINE_SCORE)
    args = parser.parse_args()

    run.MSER_DELTA, run.MSER_MIN_AREA, run.MSER_CHANNELS = args.delta, args.min_area, args.channels
    run.MIN_SCORE, run.LINE_SCORE = args.min_score, args.line_score
    run.SAVE_DEBUG = False
    print("MSER settings: delta {}, min_area {}, channels {}".format(args.delta, args.min_area, args.channels))

    with open(LABELS_PATH) as f:
        labels = json.load(f)
    names = pick_images(labels, args.n, args.seed)
    model = run.load_model(args.model)

    rows = []
    total_digits = 0
    found = {s: 0 for s in STAGES}
    for name in names:
        truth = "".join(str(box["label"]) for box in labels[name])
        original = cv2.imread(os.path.join(TEST_DIR, name))
        image = run.limit_size(original)

        hits = proposal_hits(image, labels[name], image.shape[1] / float(original.shape[1]))
        total_digits += len(labels[name])
        for s in STAGES:
            found[s] += hits[s]
        if args.recall_only:
            continue

        start = time.time()
        predicted, _, _ = run.detect(model, image, args.model, name)
        rows.append([name, truth, predicted, error_type(truth, predicted), round(time.time() - start, 2)])

    print("proposal recall ({} digits, IoU >= 0.5, upright):".format(total_digits))
    for s in STAGES:
        print("  after {}: {:.3f}".format(s, found[s] / float(total_digits)))
    if args.recall_only:
        raise SystemExit

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "pipeline_{}.csv".format(args.tag))
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "truth", "predicted", "result", "seconds"])
        writer.writerows(rows)

    results = [r[3] for r in rows]
    print("images:", len(rows))
    print("sequence accuracy: {:.3f}".format(results.count("correct") / float(len(rows))))
    for kind in ["nothing found", "missing digits", "extra digits", "wrong digits"]:
        print("  {}: {}".format(kind, results.count(kind)))
    print("average time: {:.2f} s per image".format(np.mean([r[4] for r in rows])))
    print("saved", out_path)
