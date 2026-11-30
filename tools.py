"""Image processing tools for the detection pipeline.

Region proposals (MSER, split windows), box filtering and deduplication,
and photo cleanup (size, noise, lighting). Used by run.py.
"""
import cv2
import numpy as np

from preprocess.preprocess import iou


# Proposals

def proposal_channels(image, mode="gray"):
    """Single-channel images to run MSER on.

    Args:
        image (numpy.array): color BGR uint8 image (after lighting correction).
        mode (str): "gray" (brightness only), "hsv" (gray and saturation, for
                    digits that differ from the background in color more than
                    brightness) or "bgr" (gray and each color channel).

    Returns:
        list: grayscale-like uint8 images.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if mode == "hsv":
        return [gray, cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]]
    if mode == "bgr":
        return [gray] + [image[:, :, c] for c in range(3)]
    return [gray]


def mser_boxes(channels, min_area=30, max_area_ratio=0.25, delta=5):
    """Finds MSER regions in each channel and its inverse (dark-on-light and light-on-dark).

    Args:
        channels (numpy.array or list): one grayscale uint8 image, or several.
        min_area (int): smallest region in pixels.
        max_area_ratio (float): largest region as a fraction of the image area.
        delta (int): MSER stability step; smaller finds more (less stable) regions.

    Returns:
        list: boxes as dicts with left, top, width and height values.
    """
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


def filter_boxes(boxes, image_shape, min_height_ratio=0.02, max_height_ratio=0.9,
                 min_aspect=0.15, max_aspect=1.2):
    """Keeps boxes with a plausible digit size and shape.

    Args:
        boxes (list): boxes to check.
        image_shape (tuple): (height, width, ...) of the image.
        min_height_ratio (float): smallest digit height as a fraction of the image height
                                  (never below 10 pixels).
        max_height_ratio (float): largest digit height as a fraction of the image height.
        min_aspect (float): smallest width / height (a thin 1).
        max_aspect (float): largest width / height (a wide 0 or 4).

    Returns:
        list: boxes that pass.
    """
    min_height = max(10, image_shape[0] * min_height_ratio)
    max_height = image_shape[0] * max_height_ratio
    kept = []
    for b in boxes:
        aspect = b["width"] / float(b["height"])
        if min_height <= b["height"] <= max_height and min_aspect <= aspect <= max_aspect:
            kept.append(b)
    return kept


def dedupe(boxes, max_iou=0.7):
    """Removes boxes that almost repeat a box already kept. Larger boxes are kept first.

    Args:
        boxes (list): boxes to clean up.
        max_iou (float): boxes overlapping a kept box more than this are dropped.

    Returns:
        list: remaining boxes.
    """
    ordered = sorted(boxes, key=lambda b: b["width"] * b["height"], reverse=True)
    kept = []
    for b in ordered:
        if all(iou(b, k) <= max_iou for k in kept):
            kept.append(b)
    return kept


def window_boxes(box, image_shape, aspect=0.45, step=0.25):
    """Slides digit-shaped windows across a wide box, to split touching digits.

    A box much wider than one digit (like "19" found as one MSER region) is
    covered by windows of the box's height and a typical digit width.

    Args:
        box (dict): proposal box.
        image_shape (tuple): (height, width, ...) of the image.
        aspect (float): window width / height.
        step (float): window shift as a fraction of the window width.

    Returns:
        list: the box itself if it is digit-sized, otherwise windows across it.
    """
    h = box["height"]
    w = max(1, int(round(h * aspect)))
    if box["width"] <= 1.3 * w:
        return [box]

    windows = []
    stride = max(1, int(round(w * step)))
    right = box["left"] + box["width"] - w
    lefts = list(range(box["left"], right + 1, stride))
    if lefts[-1] != right:
        lefts.append(right)  # always include a window touching the right edge
    for left in lefts:
        windows.append({"left": left, "top": box["top"], "width": w, "height": h})
    return windows


# Box geometry

def rotate_image(image, angle):
    """Rotates an image around its center, enlarging the canvas so no corner is cut off.

    Args:
        image (numpy.array): image to rotate.
        angle (float): degrees, counterclockwise.

    Returns:
        tuple: two-element tuple containing:
            rotated (numpy.array): rotated image.
            M (numpy.array): 2x3 affine matrix from original to rotated coordinates.
    """
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w, new_h = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    M[0, 2] += new_w / 2.0 - w / 2.0
    M[1, 2] += new_h / 2.0 - h / 2.0
    rotated = cv2.warpAffine(image, M, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
    return rotated, M


# Photo cleanup

def limit_size(image, min_side=300, max_side=1200):
    """Resizes the image so its longest side is between min_side and max_side.

    Large photos are shrunk to keep the pipeline fast on CPU. Small images
    (many SVHN photos are under 100 pixels wide) are enlarged, because MSER
    finds digits only a few pixels tall poorly.

    Args:
        image (numpy.array): input image.
        min_side (int): smallest allowed longest side.
        max_side (int): largest allowed longest side.

    Returns:
        numpy.array: resized (or unchanged) image.
    """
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
    """Estimates the Gaussian noise standard deviation of a grayscale image.

    Uses the median absolute deviation of the Laplacian, which is mostly
    noise in flat areas and is not fooled by a few strong edges.

    Args:
        gray (numpy.array): grayscale uint8 image.

    Returns:
        float: estimated noise sigma, in gray levels.
    """
    lap = cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F)
    mad = np.median(np.abs(lap - np.median(lap)))
    # The 3x3 Laplacian amplifies pixel noise by about sqrt(20); 1.4826 turns MAD into sigma
    return 1.4826 * mad / np.sqrt(20)


def denoise(image, sigma, min_sigma=5):
    """Removes Gaussian noise, more strongly for noisier images.

    Args:
        image (numpy.array): color BGR uint8 image.
        sigma (float): noise estimate from estimate_noise.
        min_sigma (float): below this the image is left unchanged.

    Returns:
        numpy.array: denoised image.
    """
    if sigma < min_sigma:
        return image
    strength = float(min(30, 1.2 * sigma))
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)


def fix_lighting(image, clip_limit=2.0, tile=8):
    """Corrects very dark or bright images with gamma, then evens out lighting with CLAHE.

    Works on the lightness channel only, so colors are kept.

    Args:
        image (numpy.array): color BGR uint8 image.
        clip_limit (float): CLAHE contrast limit.
        tile (int): CLAHE grid size.

    Returns:
        numpy.array: corrected image.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]

    # Gamma that moves the mean lightness toward the middle (128)
    mean = max(L.mean(), 1.0) / 255.0
    gamma = np.log(0.5) / np.log(mean)
    gamma = float(np.clip(gamma, 0.4, 2.5))
    if abs(gamma - 1.0) > 0.1:
        table = (255.0 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)
        L = cv2.LUT(L, table)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    lab[:, :, 0] = clahe.apply(L)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


if __name__ == "__main__":
    import os
    import sys


    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "train", "1.png")
    image = cv2.imread(path)
    image = limit_size(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    print("noise sigma: {:.1f}".format(estimate_noise(gray)))
    boxes = mser_boxes(gray)
    print("mser boxes:", len(boxes))
    boxes = filter_boxes(boxes, image.shape)
    print("after filter:", len(boxes))
    boxes = dedupe(boxes)
    print("after dedupe:", len(boxes))
    windows = [w for b in boxes for w in window_boxes(b, image.shape)]
    print("with split windows:", len(windows))

    vis = image.copy()
    for b in boxes:
        cv2.rectangle(vis, (b["left"], b["top"]),
                      (b["left"] + b["width"], b["top"] + b["height"]), (255, 0, 0), 1)
    os.makedirs(os.path.join("output", "debug"), exist_ok=True)
    cv2.imwrite(os.path.join("output", "debug", "tools_boxes.png"), vis)
    print("saved output/debug/tools_boxes.png")