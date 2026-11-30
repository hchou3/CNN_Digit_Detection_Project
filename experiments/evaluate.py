"""End-to-end evaluation: runs the full run.py pipeline on SVHN test photos.

Compares each reading with the true house number from boxes_test.json and
reports sequence accuracy (the whole number must be exactly right).

Run from the project root:
    python -m experiments.evaluate_pipeline --n 200 --tag baseline
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np

import run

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
    args = parser.parse_args()

    run.SAVE_DEBUG = False
    with open(LABELS_PATH) as f:
        labels = json.load(f)
    names = pick_images(labels, args.n, args.seed)
    model = run.load_model(args.model)

    rows = []
    for name in names:
        truth = "".join(str(box["label"]) for box in labels[name])
        image = run.limit_size(cv2.imread(os.path.join(TEST_DIR, name)))

        start = time.time()
        predicted, _, _ = run.detect(model, image, args.model, name)
        seconds = time.time() - start

        rows.append([name, truth, predicted, error_type(truth, predicted), round(seconds, 2)])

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