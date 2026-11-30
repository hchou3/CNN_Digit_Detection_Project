"""Image processing tools: region proposals and photo cleanup"""
import cv2
import numpy as np

from preprocess.preprocess import iou


def proposal_channels(image, mode="gray"):
    """Images to run MSER on: gray, plus saturation ("hsv") or each color channel ("bgr")."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if mode == "hsv":
        return [gray, cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]]
    if mode == "bgr":
        return [gray] + [image[:, :, c] for c in range(3)]
    return [gray]


def mser_boxes(channels, min_area=30, max_area_ratio=0.25, delta=5):
    """MSER boxes from each channel and its inverse (dark-on-light and light-on-dark digits)."""
    if isinstance(channels, np.ndarray):
        channels = [channels]
    h, w = channels[0].shape[:2]

    mser = cv2.MSER_create()
    mser.setDelta(delta)
    mser.setMinArea(min_area)
    mser.setMaxArea(int(h * w * max_area_ratio))

    boxes = []
    for channel in channels:
        for img in (channel, 255 - channel):
            _, bboxes = mser.detectRegions(img)
            for x, y, bw, bh in bboxes:
                boxes.append({"left": int(x), "top": int(y), "width": int(bw), "height": int(bh)})
    return boxes


def filter_boxes(boxes, image_shape, min_height_ratio=0.02, max_height_ratio=0.9, min_aspect=0.15, max_aspect=1.2):
    """Keeps boxes with a plausible digit height and width/height ratio."""
    min_height = max(10, image_shape[0] * min_height_ratio)
    max_height = image_shape[0] * max_height_ratio
    kept = []
    for b in boxes:
        aspect = b["width"] / float(b["height"])
        if min_height <= b["height"] <= max_height and min_aspect <= aspect <= max_aspect:
            kept.append(b)
    return kept


def dedupe(boxes, max_iou=0.7):
    """Drops boxes that almost repeat a larger box already kept."""
    kept = []
    for b in sorted(boxes, key=lambda b: b["width"] * b["height"], reverse=True):
        if all(iou(b, k) <= max_iou for k in kept):
            kept.append(b)
    return kept


def window_boxes(box, image_shape, aspect=0.45, step=0.25):
    """Splits a box too wide for one digit (touching digits like "19") into digit-width windows."""
    h = box["height"]
    w = max(1, int(round(h * aspect)))
    if box["width"] <= 1.3 * w:
        return [box]

    stride = max(1, int(round(w * step)))
    right = box["left"] + box["width"] - w
    lefts = list(range(box["left"], right + 1, stride))
    if lefts[-1] != right:
        lefts.append(right)
    return [{"left": left, "top": box["top"], "width": w, "height": h} for left in lefts]


def rotate_image(image, angle):
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w, new_h = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    M[0, 2] += new_w / 2.0 - w / 2.0
    M[1, 2] += new_h / 2.0 - h / 2.0
    return cv2.warpAffine(image, M, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE), M


def limit_size(image, min_side=300, max_side=1200):
    """Shrinks large photos for speed and enlarges small ones so MSER can find their digits."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        factor, interp = max_side / float(longest), cv2.INTER_AREA
    elif longest < min_side:
        factor, interp = min_side / float(longest), cv2.INTER_CUBIC
    else:
        return image
    return cv2.resize(image, (int(round(w * factor)), int(round(h * factor))), interpolation=interp)


def estimate_noise(gray):
    """Gaussian noise sigma from the median absolute deviation of the Laplacian."""
    lap = cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F)
    mad = np.median(np.abs(lap - np.median(lap)))
    # 3x3 Laplacian amplifies pixel noise by sqrt(20); 1.4826 turns MAD into sigma
    return 1.4826 * mad / np.sqrt(20)


def denoise(image, sigma, min_sigma=5):
    """Non-local means, stronger for noisier images; clean images are left alone."""
    if sigma < min_sigma:
        return image
    strength = float(min(30, 1.2 * sigma))
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)


def fix_lighting(image, clip_limit=2.0, tile=8):
    """Gamma toward mid brightness, then CLAHE, on the lightness channel only."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]

    mean = max(L.mean(), 1.0) / 255.0
    gamma = float(np.clip(np.log(0.5) / np.log(mean), 0.4, 2.5))
    if abs(gamma - 1.0) > 0.1:
        L = cv2.LUT(L, (255.0 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8))

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    lab[:, :, 0] = clahe.apply(L)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
