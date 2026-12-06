"""Final Project: Digit Detection and Recognition with CNNs"""
import os
import time

import cv2
import numpy as np
import torch

from tools import (mser_boxes, proposal_channels, filter_boxes, dedupe, window_boxes, limit_size,
                   estimate_noise, denoise, fix_lighting, rotate_image)
from preprocess.preprocess import crop_digit, iou, check_overlap
from training.Dataset import normalize_crop, normalize_imagenet
from training.models import ModelA, ModelB

# I/O directories
INPUT_DIR = "input_images"
OUTPUT_DIR = "graded_images"
DEBUG_DIR = os.path.join("output", "debug")

FAILURE_DIR = os.path.join(INPUT_DIR, "failures")
FAILURE_OUT = "failure_images"

MODEL = "a"  # "a" = CustomCNN, "b" = VGG16
WEIGHTS = {"a": os.path.join("weights", "CustomCNN-50-Epochs.pt"),
           "b": os.path.join("weights", "VGG16-40-Epochs.pt")}

MIN_SCORE = 0.95   # confidence needed to start a number
LINE_SCORE = 0.8   # confidence needed to join a number next to a confident digit
NMS_IOU = 0.3
SAME_DIGIT = "height"  # NMS duplicate rule: "height" (centers < 0.45 h), "width" (centers < half the mean width)
                       # or "label" (height rule for boxes with the same label, width rule otherwise)
ANGLES = [0, -30, 30, -60, 60]  # upright first, then larger rotations
DENOISE = True

MSER_DELTA = 2
MSER_MIN_AREA = 30
MSER_CHANNELS = "bgr"  # "gray", "hsv" or "bgr"
SAVE_DEBUG = False # Debug output


def load_model(name):
    model = ModelA() if name == "a" else ModelB()
    model.load_state_dict(torch.load(WEIGHTS[name], map_location="cpu"))
    model.eval()
    return model

def propose(image):
    """Denoises the image and returns the MSER proposals after each stage."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clean = denoise(image, estimate_noise(gray)) if DENOISE else image
    lit = fix_lighting(clean)

    stages = {}
    stages["mser"] = mser_boxes(proposal_channels(lit, MSER_CHANNELS), min_area=MSER_MIN_AREA, delta=MSER_DELTA)
    stages["filter"] = filter_boxes(stages["mser"], image.shape)
    stages["dedupe"] = dedupe(stages["filter"])
    stages["windows"] = [w for b in stages["dedupe"] for w in window_boxes(b)]
    return clean, stages


def classify_boxes(model, image, boxes, name):
    if not boxes:
        return np.array([], dtype=int), np.array([])

    crops = []
    for box in boxes:
        crop = crop_digit(image, box)
        if name == "b":
            crop = cv2.resize(crop, (64, 64))
            crops.append(normalize_imagenet(crop))
        else:
            crops.append(normalize_crop(crop))

    with torch.no_grad():
        probs = torch.softmax(model(torch.stack(crops)), dim=1)
    scores, labels = probs.max(dim=1)
    return labels.numpy(), scores.numpy()


def _center(b):
    return b["left"] + (b["width"] / 2.0), b["top"] + (b["height"] / 2.0)


def _same_digit(a, b, same_label=False):
    (ax, ay), (bx, by) = _center(a), _center(b)
    h = min(a["height"], b["height"])
    if abs(ay - by) >= 0.5 * h:
        return False
    if SAME_DIGIT == "height" or (SAME_DIGIT == "label" and same_label):
        return abs(ax - bx) < 0.45 * h
    # boxes on one digit overlap horizontally by more than half; neighboring digits don't
    return abs(ax - bx) < 0.25 * (a["width"] + b["width"])


def nms(boxes, labels, scores):
    """Keeps the most confident box, drops boxes on the same digit, repeats."""
    order = list(np.argsort(-scores))
    keep = []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [i for i in order
                 if iou(boxes[best], boxes[i]) <= NMS_IOU
                 and check_overlap(boxes[best], boxes[i]) < 0.5
                 and check_overlap(boxes[i], boxes[best]) < 0.5
                 and not _same_digit(boxes[best], boxes[i], labels[best]==labels[i])]
    return [boxes[i] for i in keep], labels[keep], scores[keep]


def _in_line(a, b):
    ha, hb = a["height"], b["height"]
    if min(ha, hb) < 0.6 * max(ha, hb):
        return False
    overlap = min(a["top"] + ha, b["top"] + hb) - max(a["top"], b["top"])
    if overlap < 0.5 * min(ha, hb):
        return False
    gap = max(a["left"], b["left"]) - min(a["left"]+a["width"], b["left"]+b["width"])
    return gap < max(ha, hb)


def best_line(boxes, scores):
    """Hysteresis grouping: confident digits start a row, weaker digits in line with it join.

    Returns the indices of the row with the most digits (ties: higher mean confidence).
    """
    unused = set(range(len(boxes)))
    best, best_key = [], (0, 0.0)
    for seed in sorted(unused, key=lambda i: -scores[i]):
        if seed not in unused or scores[seed] < MIN_SCORE:
            continue
        row = [seed]
        unused.discard(seed)
        added = True
        while added:
            added = False
            for i in list(unused):
                if any(_in_line(boxes[i], boxes[j]) for j in row):
                    row.append(i)
                    unused.discard(i)
                    added = True
        key = (len(row), float(np.mean(scores[row])))
        if key > best_key:
            best, best_key = row, key
    return best


def save_debug(image, proposals, labels, scores, name):
    """Blue: every proposal. Green: candidate digits, with class and confidence."""
    out = image.copy()
    for box, label, score in zip(proposals, labels, scores):
        x0, y0 = box["left"], box["top"]
        x1, y1 = x0 + box["width"], y0 + box["height"]
        color = (0, 255, 0) if label != 10 and score >= LINE_SCORE else (255, 0, 0)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 1)
        if label != 10:
            cv2.putText(out, "{} {:.2f}".format(label, score), (x0, max(y0 - 2, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    os.makedirs(DEBUG_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(DEBUG_DIR, "debug_" + name), out)


def read_number(model, image, model_name):
    """Proposals -> CNN -> thresholds -> NMS -> best row, on one upright image."""
    clean, stages = propose(image)
    boxes = stages["windows"]
    labels, scores = classify_boxes(model, clean, boxes, model_name)
    debug = (boxes, labels, scores)

    keep = [i for i in range(len(boxes)) if labels[i] != 10 and scores[i] >= LINE_SCORE]
    boxes, labels, scores = nms([boxes[i] for i in keep], labels[keep], scores[keep])

    row = sorted(best_line(boxes, scores), key=lambda i: _center(boxes[i])[0])
    return [boxes[i] for i in row], [int(labels[i]) for i in row], [float(scores[i]) for i in row], debug


def _corners(b, M):
    pts = np.array([[b["left"], b["top"]], [b["left"]+b["width"], b["top"]],
                    [b["left"]+b["width"], b["top"]+b["height"]], [b["left"], b["top"]+b["height"]]],
                   dtype=np.float64)
    if M is not None:
        pts = cv2.transform(pts.reshape(-1, 1, 2), cv2.invertAffineTransform(M)).reshape(-1, 2)
    return pts


def detect(model, image, model_name, name):
    """Reads the number upright; tries the other angles only if a digit is not confident.

    Readings are compared by confident digits, then total digits. On a tie the
    earlier angle in ANGLES (the smaller rotation) is kept.
    """
    best = None
    for angle in ANGLES:
        rotated, M = rotate_image(image, angle) if angle else (image, None)
        boxes, labels, scores, debug = read_number(model, rotated, model_name)
        confident = sum(s >= MIN_SCORE for s in scores)
        key = (confident, len(labels))
        if best is None or key > best[0]:
            best = (key, rotated, M, boxes, labels, debug)
        if angle == 0 and labels and confident == len(labels):
            break

    _, rotated, M, boxes, labels, debug = best
    if SAVE_DEBUG:
        save_debug(rotated, debug[0], debug[1], debug[2], name)

    text = "".join(str(l) for l in labels)
    return text, [_corners(b, M) for b in boxes], labels


def annotate(image, corners, labels, text):
    out = image.copy()
    thick = max(1, int(round(max(image.shape[:2]) / 400)))
    font = max(0.5, max(image.shape[:2]) / 800.0)

    for pts, label in zip(corners, labels):
        cv2.polylines(out, [np.round(pts).astype(np.int32)], True, (0, 255, 0), thick)
        x, y = pts[np.argmin(pts[:, 1])]  # label above the top corner
        cv2.putText(out, str(label), (int(x), max(int(y) - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    font, (0, 0, 255), thick)

    cv2.putText(out, text if text else "no digits", (10, int(30 * font) + 10),
                cv2.FONT_HERSHEY_SIMPLEX, font * 1.2, (0, 0, 255), thick + 1)
    return out

def run(input_dir, output_dir, model_name):
    if not os.path.exists(WEIGHTS[model_name]):
        raise SystemExit("missing weights file: " + WEIGHTS[model_name])
    if not os.path.isdir(input_dir):
        raise SystemExit("missing folder: " + input_dir)

    model = load_model(model_name)
    os.makedirs(output_dir, exist_ok=True)
    results = []

    for f in sorted(os.listdir(input_dir)):
        if not f.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        name = os.path.splitext(f)[0] + ".png"
        image = cv2.imread(os.path.join(input_dir, f))
        image = limit_size(image)
        text, corners, labels = detect(model, image, model_name, name)
        out = annotate(image, corners, labels, text)
        cv2.imwrite(os.path.join(output_dir, name), out)
        results.append(out)

    print("Images written to:", output_dir)
    return results

def stack(top, bottom, gap=15):
    """Scales both strips to the same width and stacks them, with a white gap between."""
    width = max(top.shape[1], bottom.shape[1])
    rows = [cv2.resize(s, (width, int(s.shape[0] * width / s.shape[1]))) for s in (top, bottom)]
    return np.vstack([rows[0], np.full((gap, width, 3), 255, np.uint8), rows[1]])

def figure_3(images, height=600, gap=15):
    row = []
    for image in images:
        width = int(image.shape[1] * height / image.shape[0])
        row.append(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA))
        row.append(np.full((height, gap, 3), 255, np.uint8))  # white gap
    return np.hstack(row[:-1])

if __name__ == "__main__":
    start = time.time()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    successes = run(INPUT_DIR, OUTPUT_DIR, MODEL)
    failures = run(FAILURE_DIR, FAILURE_OUT, MODEL)
    cv2.imwrite(os.path.join(FAILURE_OUT, "figure_3.png"), stack(figure_3(successes), figure_3(failures)))
    print("Time Elapsed: {:.1f} s".format(time.time() - start))
