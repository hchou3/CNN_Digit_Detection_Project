"""End-to-end evaluation of run.py on SVHN test photos: sequence accuracy and proposal recall

    python -m experiments.evaluate --n 200 --tag baseline
    python -m experiments.evaluate --n 200 --recall-only --delta 3 --channels hsv
    python -m experiments.evaluate --n 300 --seed 1 --tag diag --diagnose
    python -m experiments.evaluate --n 300 --seed 1 --tag rcnn_width --diagnose --same-digit width --weights weights/CustomCNN-50-Epochs-RCNN.pt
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
CAUSES = ["not proposed", "misread or low score", "lost in nms / grouping", "extra digit", "other"]


def pick_images(labels, n, seed):
    """Same random sample of test images every run, in numeric order."""
    names = sorted(labels, key=lambda name: int(name.split(".")[0]))
    picked = np.random.RandomState(seed).choice(len(names), size=min(n, len(names)), replace=False)
    return [names[i] for i in sorted(picked)]


def _match(box, digits, min_iou=0.5, center=0.25):
    """Index of the labeled digit this box is (IoU >= min_iou and centered on it), else None."""
    scores = [iou(box, d) for d in digits]
    best = int(np.argmax(scores))
    d = digits[best]
    off = abs(box["left"] + box["width"] / 2.0 - d["left"] - d["width"] / 2.0)
    return best if scores[best] >= min_iou and off < center * d["width"] else None


def _group(boxes, labels, scores):
    """run.py's steps after the CNN: thresholds, NMS, best row, left to right."""
    keep = [i for i in range(len(boxes)) if labels[i] != run.BACKGROUND and scores[i] >= run.LINE_SCORE]
    if not keep:
        return ""
    boxes, labels, scores = run.nms([boxes[i] for i in keep], labels[keep], scores[keep])
    row = sorted(run.best_line(boxes, labels, scores), key=lambda i: run._center(boxes[i])[0])
    return "".join(str(int(labels[i])) for i in row)


def diagnose(model, model_name, clean, stages, digits, truth, predicted):
    """Oracle readings and the stage that lost this photo (upright only).

    A: digitStruct boxes -> CNN -> grouping (perfect proposals).
    B: our proposals -> digitStruct labels -> grouping (perfect classifier).
    """
    boxes_a = [{k: int(round(d[k])) for k in ["left", "top", "width", "height"]} for d in digits]
    labels_a, scores_a = run.classify_boxes(model, clean, boxes_a, model_name)
    oracle_a = _group(boxes_a, labels_a, scores_a)

    proposals = stages["windows"]
    matched = [_match(b, digits) for b in proposals]
    labels_b = np.array([run.BACKGROUND if m is None else digits[m]["label"] for m in matched])
    oracle_b = _group(proposals, labels_b, np.ones(len(proposals)))

    labels, scores = run.classify_boxes(model, clean, proposals, model_name)
    proposed = set(m for m in matched if m is not None)
    read = set(m for m, l, s in zip(matched, labels, scores)
               if m is not None and l == digits[m]["label"] and s >= run.LINE_SCORE)

    if predicted == truth:
        cause = ""
    elif len(proposed) < len(digits):
        cause = CAUSES[0]
    elif len(read) < len(digits):
        cause = CAUSES[1]
    elif len(predicted) < len(truth):
        cause = CAUSES[2]
    elif len(predicted) > len(truth):
        cause = CAUSES[3]
    else:
        cause = CAUSES[4]
    return oracle_a, oracle_b, cause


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
    parser.add_argument("--diagnose", action="store_true", help="oracle tests and the stage that lost each photo")
    parser.add_argument("--delta", type=int, default=run.MSER_DELTA)
    parser.add_argument("--min-area", type=int, default=run.MSER_MIN_AREA)
    parser.add_argument("--channels", default=run.MSER_CHANNELS, choices=["gray", "hsv", "bgr"])
    parser.add_argument("--min-score", type=float, default=run.MIN_SCORE)
    parser.add_argument("--line-score", type=float, default=run.LINE_SCORE)
    parser.add_argument("--same-digit", default=run.SAME_DIGIT, choices=["height", "width"])
    parser.add_argument("--weights", default=None, help="weights file to use instead of run.py's")
    args = parser.parse_args()

    run.MSER_DELTA, run.MSER_MIN_AREA, run.MSER_CHANNELS = args.delta, args.min_area, args.channels
    run.MIN_SCORE, run.LINE_SCORE, run.SAME_DIGIT = args.min_score, args.line_score, args.same_digit
    if args.weights:
        run.WEIGHTS[args.model] = args.weights
    run.SAVE_DEBUG = False
    print("MSER settings: delta {}, min_area {}, channels {}".format(args.delta, args.min_area, args.channels))
    print("weights: {}, same-digit rule: {}".format(run.WEIGHTS[args.model], run.SAME_DIGIT))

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
        scale = image.shape[1] / float(original.shape[1])
        digits = [{"left": d["left"] * scale, "top": d["top"] * scale, "width": d["width"] * scale,
                   "height": d["height"] * scale, "label": int(d["label"])} for d in labels[name]]

        clean, stages = run.propose(image)
        total_digits += len(digits)
        for s in STAGES:
            found[s] += sum(1 for d in digits if any(iou(d, b) >= 0.5 for b in stages[s]))
        if args.recall_only:
            continue

        start = time.time()
        predicted, _, _ = run.detect(model, image, args.model, name)
        row = [name, truth, predicted, error_type(truth, predicted), round(time.time() - start, 2)]
        if args.diagnose:
            row += diagnose(model, args.model, clean, stages, digits, truth, predicted)
        rows.append(row)

    print("proposal recall ({} digits, IoU >= 0.5, upright):".format(total_digits))
    for s in STAGES:
        print("  after {}: {:.3f}".format(s, found[s] / float(total_digits)))
    if args.recall_only:
        raise SystemExit

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "pipeline_{}.csv".format(args.tag))
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["image", "truth", "predicted", "result", "seconds"]
        writer.writerow(header + ["oracle_boxes", "oracle_labels", "lost_at"] if args.diagnose else header)
        writer.writerows(rows)

    results = [r[3] for r in rows]
    print("images:", len(rows))
    print("sequence accuracy: {:.3f}".format(results.count("correct") / float(len(rows))))
    for kind in ["nothing found", "missing digits", "extra digits", "wrong digits"]:
        print("  {}: {}".format(kind, results.count(kind)))
    print("average time: {:.2f} s per image".format(np.mean([r[4] for r in rows])))

    if args.diagnose:
        print("A, perfect boxes (digitStruct boxes -> CNN -> grouping): {:.3f}".format(
            np.mean([r[5] == r[1] for r in rows])))
        print("B, perfect labels (our proposals -> digitStruct labels -> grouping): {:.3f}".format(
            np.mean([r[6] == r[1] for r in rows])))
        print("where the failed photos were lost:")
        for cause in CAUSES:
            print("  {}: {}".format(cause, sum(r[7] == cause for r in rows)))
    print("saved", out_path)