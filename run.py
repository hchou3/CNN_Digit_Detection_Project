import os
import time

import cv2
import numpy as np
import torch

from tools import (mser_boxes, proposal_channels, filter_boxes, dedupe, window_boxes, limit_size, estimate_noise, denoise,
                   fix_lighting, rotate_image)
from preprocess.preprocess import crop_digit, iou, check_overlap
from training.Dataset import normalize_crop, normalize_imagenet
from training.models import ModelA, ModelB

os.chdir(os.path.dirname(os.path.abspath(__file__)))

INPUT_DIR = "input_images"
OUTPUT_DIR = "graded_images"
DEBUG_DIR = os.path.join("output", "debug")

MODEL = "a" # Set "a" or "b"
WEIGHTS = {"a": os.path.join("weights", "CustomCNN-50-Epochs.pt"),
           "b": os.path.join("weights", "VGG16-40-Epochs.pt")}

BACKGROUND = 10
MIN_SCORE = 0.95
LINE_SCORE = 0.8

NMS_IOU = 0.3
ANGLES = [0, -30, 30, -60, 60]

MSER_DELTA = 2           # smaller finds more, less stable regions
MSER_MIN_AREA = 30       # smallest region in pixels
MSER_CHANNELS = "bgr"   # "gray", "hsv" or "bgr"
SAVE_DEBUG = True  # set False for the final submission


def load_model(name):
    model = ModelA() if name == "a" else ModelB(pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS[name], map_location="cpu"))
    model.eval()
    return model


def classify_boxes(model, image, boxes, name):
    if not boxes:
        return np.array([], dtype=int), np.array([])

    crops = []
    for box in boxes:
        crop = crop_digit(image, box)  # 32x32, same as the training crops
        if name == "b":
            crop = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_LINEAR)
            crops.append(normalize_imagenet(crop))
        else:
            crops.append(normalize_crop(crop))

    with torch.no_grad():
        probs = torch.softmax(model(torch.stack(crops)), dim=1)
    scores, labels = probs.max(dim=1)
    return labels.numpy(), scores.numpy()


def same_digit(a, b):
    """True if two boxes sit on the same digit: centers too close for neighboring digits."""
    ax, ay = a["left"] + a["width"] / 2.0, a["top"] + a["height"] / 2.0
    bx, by = b["left"] + b["width"] / 2.0, b["top"] + b["height"] / 2.0
    h = min(a["height"], b["height"])
    return abs(ax - bx) < 0.45 * h and abs(ay - by) < 0.5 * h

def nms(boxes, labels, scores, max_iou=NMS_IOU):
    """Greedy non-maximum suppression: keep the most confident box, drop boxes on the same digit, repeat.

    A box is dropped if it overlaps the kept box (IoU), lies mostly inside it or
    around it, or is centered on the same spot.

    Returns:
        tuple: the remaining boxes, labels and scores.
    """
    order = list(np.argsort(-scores))
    keep = []
    while order:
        best = order.pop(0)
        keep.append(best)
        order = [i for i in order
                 if iou(boxes[best], boxes[i]) <= max_iou
                 and check_overlap(boxes[best], boxes[i]) < 0.5
                 and check_overlap(boxes[i], boxes[best]) < 0.5
                 and not same_digit(boxes[best], boxes[i])]
    return [boxes[i] for i in keep], labels[keep], scores[keep]


def in_line(a, b):
    """True if two boxes could be neighboring digits of one number.

    Similar height, overlapping vertically, and a horizontal gap smaller than a digit height.
    """
    ha, hb = a["height"], b["height"]
    if min(ha, hb) < 0.6 * max(ha, hb):
        return False
    overlap = min(a["top"] + ha, b["top"] + hb) - max(a["top"], b["top"])
    if overlap < 0.5 * min(ha, hb):
        return False
    gap = max(a["left"], b["left"]) - min(a["left"] + a["width"], b["left"] + b["width"])
    return gap < max(ha, hb)


def best_line(boxes, labels, scores):
    """Groups digits into rows and returns the indices of the most likely house number.

    Rows grow from confident digits (MIN_SCORE) and may add weaker digits
    (LINE_SCORE) that sit in line with a digit already in the row. The row with
    the most digits wins; ties go to the higher average confidence.

    Returns:
        list: indices of the digits in the chosen row.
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
                if any(in_line(boxes[i], boxes[j]) for j in row):
                    row.append(i)
                    unused.discard(i)
                    added = True
        key = (len(row), float(np.mean(scores[row])))
        if key > best_key:
            best, best_key = row, key
    return best


def save_debug(image, proposals, labels, scores, name):
    """Blue: every proposal. Green: digits that passed. Text: class and confidence."""
    out = image.copy()
    for box, label, score in zip(proposals, labels, scores):
        x0, y0 = box["left"], box["top"]
        x1, y1 = x0 + box["width"], y0 + box["height"]
        passed = label != BACKGROUND and score >= LINE_SCORE
        color = (0, 255, 0) if passed else (255, 0, 0)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 1)
        if label != BACKGROUND:
            cv2.putText(out, "{} {:.2f}".format(label, score), (x0, max(y0 - 2, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    os.makedirs(DEBUG_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(DEBUG_DIR, "debug_" + name), out)


def read_number(model, image, model_name):
    """Runs proposals, classification, NMS and line grouping on one (upright) image.

    Args:
        model (nn.Module): trained classifier.
        image (numpy.array): color BGR uint8 image.
        model_name (str): "a" or "b".

    Returns:
        tuple: four-element tuple containing:
            boxes (list): digit boxes in reading order.
            labels (list): digit of each box.
            scores (list): confidence of each digit.
            debug (tuple): all proposals with their labels and scores, for save_debug.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clean = denoise(image, estimate_noise(gray))

    lit = fix_lighting(clean)

    boxes = mser_boxes(proposal_channels(lit, MSER_CHANNELS), min_area=MSER_MIN_AREA, delta=MSER_DELTA)
    boxes = filter_boxes(boxes, image.shape)
    boxes = dedupe(boxes)
    boxes = [w for b in boxes for w in window_boxes(b, image.shape)]

    labels, scores = classify_boxes(model, clean, boxes, model_name)
    debug = (boxes, labels, scores)

    # Candidate digits: not background and at least LINE_SCORE confident
    keep = [i for i in range(len(boxes)) if labels[i] != BACKGROUND and scores[i] >= LINE_SCORE]
    boxes, labels, scores = [boxes[i] for i in keep], labels[keep], scores[keep]

    boxes, labels, scores = nms(boxes, labels, scores)

    # Keep the most likely row of digits (the house number), read left to right
    row = best_line(boxes, labels, scores)
    row = sorted(row, key=lambda i: boxes[i]["left"] + boxes[i]["width"] / 2.0)
    return [boxes[i] for i in row], [int(labels[i]) for i in row], [float(scores[i]) for i in row], debug


def detect(model, image, model_name, name):
    """Reads the house number at several rotations and keeps the best reading.

    A tilted number becomes nearly level in one of the rotated copies. The
    reading with the most digits wins; ties go to the higher average confidence.

    Args:
        model (nn.Module): trained classifier.
        image (numpy.array): color BGR uint8 image (already resized by limit_size).
        model_name (str): "a" or "b".
        name (str): image file name, for the debug image.

    Returns:
        tuple: three-element tuple containing:
            text (str): digit sequence found ("" if none).
            corners (list): four (x, y) corners of each digit box in the original image.
            labels (list): digit of each box.
    """
    best = None
    for angle in ANGLES:
        rotated, M = rotate_image(image, angle) if angle else (image, None)
        boxes, labels, scores, debug = read_number(model, rotated, model_name)
        confident = sum(1 for s in scores if s >= MIN_SCORE)
        key = (confident, len(labels), -abs(angle), np.mean(scores) if scores else 0.0)
        if best is None or key > best[0]:
            best = (key, angle, rotated, M, boxes, labels, debug)
        # Upright reading is clean: every digit confident, so skip the rotations
        if angle == 0 and labels and confident == len(labels):
            break

    _, angle, rotated, M, boxes, labels, debug = best
    if SAVE_DEBUG:
        save_debug(rotated, debug[0], debug[1], debug[2], name)

    # Map each box's corners back to the original image
    corners = []
    for b in boxes:
        pts = np.array([[b["left"], b["top"]], [b["left"] + b["width"], b["top"]],
                        [b["left"] + b["width"], b["top"] + b["height"]], [b["left"], b["top"] + b["height"]]],
                       dtype=np.float64)
        if M is not None:
            pts = cv2.transform(pts.reshape(-1, 1, 2), cv2.invertAffineTransform(M)).reshape(-1, 2)
        corners.append(pts)

    text = "".join(str(l) for l in labels)
    return text, corners, labels


def annotate(image, corners, labels, text):
    """Draws each digit box (tilted if the number was tilted), its label and the full sequence."""
    out = image.copy()
    thick = max(1, int(round(max(image.shape[:2]) / 400)))
    font = max(0.5, max(image.shape[:2]) / 800.0)

    for pts, label in zip(corners, labels):
        cv2.polylines(out, [np.round(pts).astype(np.int32)], True, (0, 255, 0), thick)
        x, y = pts[np.argmin(pts[:, 1])]  # write the label above the box's top corner
        cv2.putText(out, str(label), (int(x), max(int(y) - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    font, (0, 0, 255), thick)

    cv2.putText(out, text if text else "no digits", (10, int(30 * font) + 10),
                cv2.FONT_HERSHEY_SIMPLEX, font * 1.2, (0, 0, 255), thick + 1)
    return out


if __name__ == "__main__":
    if not os.path.exists(WEIGHTS[MODEL]):
        raise SystemExit("missing weights file: " + WEIGHTS[MODEL])
    if not os.path.isdir(INPUT_DIR):
        raise SystemExit("missing folder: " + INPUT_DIR)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = load_model(MODEL)

    for i in range(1, 6):
        name = "{}.png".format(i)
        matches = [f for f in os.listdir(INPUT_DIR) if os.path.splitext(f)[0] == str(i)]
        image = cv2.imread(os.path.join(INPUT_DIR, matches[0])) if matches else None
        if image is None:
            print(name + ": not found, skipped")
            continue

        start = time.time()
        image = limit_size(image)
        text, corners, labels = detect(model, image, MODEL, name)
        cv2.imwrite(os.path.join(OUTPUT_DIR, name), annotate(image, corners, labels, text))
        print("{}: {} ({:.1f} s)".format(name, text if text else "no digits", time.time() - start))

    print("Images written to:", OUTPUT_DIR)