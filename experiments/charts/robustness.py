"""Robustness of the full pipeline to Gaussian noise, brightness, rotation and scale/placement

Each held-out test photo is changed by one perturbation at a time and read by run.py.
Results are appended to experiments/results/robustness.csv, one row per (perturbation, level).

    python -m experiments.robustness
    python -m experiments.robustness --types noise brightness --n 80
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np

import run
from tools import rotate_image
from experiments.evaluate import pick_images, TEST_DIR, LABELS_PATH, OUT_DIR

LEVELS = {
    "noise": [0, 10, 20, 30, 40],               # Gaussian sigma, pipeline with denoising
    "noise_no_denoise": [0, 10, 20, 30, 40],    # same, denoising switched off
    "brightness": [0.3, 0.5, 0.7, 1.0, 1.3, 1.6],
    "rotation": [0, 15, 30, 45, 60, 90],        # degrees
    "scale": [1.0, 0.75, 0.5, 0.35, 0.25],      # size of the photo inside a frame of the same size
}


def perturb(image, kind, level, rng):
    if kind.startswith("noise"):
        noisy = image.astype(np.float32) + rng.normal(0, level, image.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if kind == "brightness":
        return np.clip(image.astype(np.float32) * level, 0, 255).astype(np.uint8)
    if kind == "rotation":
        return rotate_image(image, level)[0] if level else image
    if kind == "scale":
        # shrink the photo and paste it at a random place on a blurred copy of itself
        h, w = image.shape[:2]
        small = cv2.resize(image, (max(1, int(w * level)), max(1, int(h*level))), interpolation=cv2.INTER_AREA)
        frame = cv2.blur(image, (31, 31))
        y = rng.randint(0, h - small.shape[0] + 1)
        x = rng.randint(0, w - small.shape[1] + 1)
        frame[y:y+small.shape[0], x:x+small.shape[1]] = small
        return frame
    raise ValueError(kind)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=80)
    parser.add_argument("--seed", type=int, default=2, help="2 = the held-out photos")
    parser.add_argument("--types", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    parser.add_argument("--same-digit", default=run.SAME_DIGIT, choices=["height", "width", "label"])
    args = parser.parse_args()

    run.SAVE_DEBUG = False
    run.SAME_DIGIT = args.same_digit
    with open(LABELS_PATH) as f:
        labels = json.load(f)
    names = pick_images(labels, args.n, args.seed)
    model = run.load_model(run.MODEL)
    originals = {n: run.limit_size(cv2.imread(os.path.join(TEST_DIR, n))) for n in names}
    truth = {n: "".join(str(b["label"]) for b in labels[n]) for n in names}
    print("{} photos, model {}, same-digit rule {}".format(len(names), run.MODEL, run.SAME_DIGIT))

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "robustness.csv")
    new_file = not os.path.exists(out_path)
    denoise = run.denoise

    for kind in args.types:
        run.denoise = (lambda image, sigma: image) if kind == "noise_no_denoise" else denoise
        for level in LEVELS[kind]:
            rng = np.random.RandomState(0)  # same noise and placement for every run
            correct, seconds = 0, []
            for name in names:
                image = perturb(originals[name], kind, level, rng)
                start = time.time()
                predicted = run.detect(model, image, run.MODEL, name)[0]
                seconds.append(time.time() - start)
                correct += (predicted == truth[name])
            accuracy = correct / float(len(names))
            print("{} {}: accuracy {:.3f}, {:.2f} s per photo".format(kind, level, accuracy, np.mean(seconds)))

            with open(out_path, "a", newline="") as f:
                writer = csv.writer(f)
                if new_file:
                    writer.writerow(["perturbation", "level", "accuracy", "photos", "seconds", "same_digit"])
                    new_file = False
                writer.writerow([kind, level, round(accuracy, 4), len(names), round(np.mean(seconds), 2), run.SAME_DIGIT])
    run.denoise = denoise
    print("saved", out_path)