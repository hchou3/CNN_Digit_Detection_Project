"""Ranks correctly read SVHN test photos by scale, tilt, location and lighting, to pick graded images

    python -m experiments.pick_graded
    python -m experiments.pick_graded --results experiments/results/pipeline_label.csv
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

# I/O directories
TEST_DIR = os.path.join("data", "test")
LABELS_PATH = os.path.join("data", "processed", "boxes_test.json")
OUT_DIR = os.path.join("output", "debug")


def measure(image, boxes):
    """Digit height share, tilt of the digit row (degrees), off-center distance and brightness."""
    h, w = image.shape[:2]
    heights = [b["height"] for b in boxes]
    cx = np.array([b["left"] + b["width"] / 2.0 for b in boxes])
    cy = np.array([b["top"] + b["height"] / 2.0 for b in boxes])

    tilt = 0.0
    if len(boxes) > 1 and np.ptp(cx) > 0:
        tilt = abs(np.degrees(np.arctan(np.polyfit(cx, cy, 1)[0])))
    off = np.hypot(cx.mean() / w - 0.5, cy.mean() / h - 0.5)
    brightness = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean()
    return {"scale": np.mean(heights) / h, "tilt": tilt, "off_center": off, "brightness": brightness}


def save_sheet(picks, filename, height=120):
    """One row per category, each photo with its file name."""
    rows = []
    for category, names in picks:
        tiles = []
        for name in names:
            img = cv2.imread(os.path.join(TEST_DIR, name))
            img = cv2.resize(img, (int(img.shape[1] * height / float(img.shape[0])), height))
            cv2.putText(img, name, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
            tiles.append(img)
        row = np.hstack(tiles)
        label = np.zeros((height, 140, 3), np.uint8)
        cv2.putText(label, category, (5, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        rows.append(np.hstack([label, row]))
    width = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.zeros((height, width - r.shape[1], 3), np.uint8)]) for r in rows]
    os.makedirs(OUT_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(OUT_DIR, filename), np.vstack(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=os.path.join("experiments", "results", "pipeline_diag.csv"))
    parser.add_argument("--top", type=int, default=6)
    args = parser.parse_args()

    with open(LABELS_PATH) as f:
        labels = json.load(f)
    with open(args.results) as f:
        correct = [r["image"] for r in csv.DictReader(f) if r["predicted"] == r["truth"]]
    print("correctly read photos:", len(correct))

    stats = {name: measure(cv2.imread(os.path.join(TEST_DIR, name)), labels[name]) for name in correct}

    def ranked(key, reverse=False):
        return sorted(correct, key=lambda n: stats[n][key], reverse=reverse)[:args.top]

    picks = [("small digits", ranked("scale")),
             ("large digits", ranked("scale", reverse=True)),
             ("tilted", ranked("tilt", reverse=True)),
             ("off center", ranked("off_center", reverse=True)),
             ("dark", ranked("brightness")),
             ("bright", ranked("brightness", reverse=True))]

    for category, names in picks:
        print(category)
        for n in names:
            s = stats[n]
            print("  {}  scale {:.2f}  tilt {:.0f} deg  off-center {:.2f}  brightness {:.0f}".format(
                n, s["scale"], s["tilt"], s["off_center"], s["brightness"]))

    save_sheet(picks, "graded_candidates.png")
    print("saved", os.path.join(OUT_DIR, "graded_candidates.png"))