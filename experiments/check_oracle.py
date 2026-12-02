"""Where oracle A (digitStruct boxes -> CNN -> grouping) loses digits, photo by photo

    python -m experiments.check_oracle
"""
import csv
import json
import os

import cv2
import numpy as np

import run
from preprocess.preprocess import iou, check_overlap

# I/O directories
TEST_DIR = os.path.join("data", "test")
LABELS_PATH = os.path.join("data", "processed", "boxes_test.json")
CSV_PATH = os.path.join("experiments", "results", "pipeline_diag.csv")


def why_dropped(boxes, scores, i):
    """The NMS rule that removes box i (the first stronger box it collides with)."""
    for j in np.argsort(-scores):
        if j == i or scores[j] < scores[i]:
            continue
        if iou(boxes[j], boxes[i]) > run.NMS_IOU:
            return "iou"
        if check_overlap(boxes[j], boxes[i]) >= 0.5 or check_overlap(boxes[i], boxes[j]) >= 0.5:
            return "overlap"
        if run._same_digit(boxes[j], boxes[i]):
            return "same_digit"
    return ""


if __name__ == "__main__":
    run.SAVE_DEBUG = False
    with open(LABELS_PATH) as f:
        labels = json.load(f)
    with open(CSV_PATH) as f:
        failed = [r for r in csv.DictReader(f) if r["oracle_boxes"] != r["truth"]]
    model = run.load_model(run.MODEL)

    counts = {"low score": 0, "background": 0, "misread": 0, "iou": 0, "overlap": 0, "same_digit": 0, "row": 0}
    for r in failed:
        original = cv2.imread(os.path.join(TEST_DIR, r["image"]))
        image = run.limit_size(original)
        scale = image.shape[1] / float(original.shape[1])
        boxes = [{k: int(round(d[k] * scale)) for k in ["left", "top", "width", "height"]} for d in labels[r["image"]]]
        truth = [int(d["label"]) for d in labels[r["image"]]]

        clean, _ = run.propose(image)
        pred, scores = run.classify_boxes(model, clean, boxes, run.MODEL)
        notes = []
        for i, (t, p, s) in enumerate(zip(truth, pred, scores)):
            if p == 10:
                note = "background"
            elif p != t:
                note = "misread"
            elif s < run.LINE_SCORE:
                note = "low score"
            else:
                note = why_dropped(boxes, scores, i) or "row"
            notes.append("{}->{} {:.2f} {}".format(t, p, s, note))

        for n in notes:
            counts[n.split(" ", 2)[2]] += 1
        reading = r["oracle_boxes"]
        if reading == "":
            reading = "-" 
        details = " ; ".join(notes)  
        print(r["image"], r["truth"], "A:", reading, "|", details)

    print()
    print("digit outcomes in failed oracle-A photos ('row' = kept by NMS):")
    for k, v in counts.items():
        print("  {}: {}".format(k, v))