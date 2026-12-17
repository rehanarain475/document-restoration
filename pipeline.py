"""All image processing steps of the project. The values come from settings.py."""
import cv2
import numpy as np

import settings
from features import find_shapes, letter_height, remove_pale_shapes


# ---------- Step 1: preprocessing ----------
def to_gray(img, channel=None):
    """Get one brightness channel from a color (BGR) image."""
    channel = channel or settings.COLOR_CHANNEL
    if channel == "lab":
        return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
    if channel == "hsv":
        return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def small_letter_height(gray):
    """Middle height of the shapes on the page, without dots and very big shapes."""
    text = 255 - threshold(correct_background(gray), "global")
    contours, _ = cv2.findContours(text, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    heights = [cv2.boundingRect(c)[3] for c in contours]
    heights = [h for h in heights if 5 <= h < gray.shape[0] / 3]
    return np.median(heights) if heights else settings.MIN_LETTER_HEIGHT


def resize_if_needed(gray):
    """Shrink very large pages and enlarge pages with very small letters."""
    width = gray.shape[1]
    if width > 2500:
        scale = 2500 / width
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    scale = int(np.ceil(settings.MIN_LETTER_HEIGHT / small_letter_height(gray)))
    scale = min(scale, 4)
    if scale > 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return gray


def rotate(img, angle, border=cv2.BORDER_REPLICATE):
    h, w = img.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(img, matrix, (w, h), borderMode=border)


def find_angle(gray):
    """Try small angles. When text lines are straight, rows change sharply
    between text and empty space, so we keep the angle with the sharpest change."""
    text = 255 - threshold(correct_background(gray), "global")
    best_angle, best_score = 0, 0
    for angle in np.arange(-5, 5.5, 0.5):
        rows = rotate(text, angle, cv2.BORDER_CONSTANT).sum(axis=1, dtype=float)
        score = np.sum(np.diff(rows) ** 2)
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def straighten(gray):
    angle = find_angle(gray)
    return (rotate(gray, angle) if angle != 0 else gray), angle


# ---------- Step 2: noise removal ----------
def remove_noise(img, method=None, kernel=None):
    method = method or settings.NOISE_FILTER
    kernel = kernel or settings.NOISE_KERNEL
    if method == "median":          # middle value of the neighbours
        return cv2.medianBlur(img, kernel)
    if method == "gaussian":        # weighted average of the neighbours
        return cv2.GaussianBlur(img, (kernel, kernel), 0)
    if method == "bilateral":       # average of neighbours with similar brightness
        return cv2.bilateralFilter(img, kernel, 50, 50)
    return img


# ---------- Step 3: background correction (our own NumPy algorithm) ----------
def estimate_background(img, block=None):
    """Find the paper brightness in every block and join the blocks smoothly."""
    block = block or settings.BLOCK_SIZE
    h, w = img.shape
    rows = int(np.ceil(h / block))
    cols = int(np.ceil(w / block))

    # paper is brighter than ink, so a high percentile is the paper brightness
    grid = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            part = img[r * block:(r + 1) * block, c * block:(c + 1) * block]
            grid[r, c] = np.percentile(part, settings.PAPER_PERCENTILE)

    # interpolate along the width, then along the height
    x_centre = np.arange(cols) * block + block / 2
    y_centre = np.arange(rows) * block + block / 2
    wide = np.zeros((rows, w))
    for r in range(rows):
        wide[r] = np.interp(np.arange(w), x_centre, grid[r])
    background = np.zeros((h, w))
    for x in range(w):
        background[:, x] = np.interp(np.arange(h), y_centre, wide[:, x])
    return background


def divide_background(img, background):
    """Divide by the background, so stains and shadows become white."""
    background = np.maximum(background, 1)      # avoid divide by zero
    return np.clip(img / background * 255, 0, 255).astype(np.uint8)


def correct_background(img, block=None):
    return divide_background(img, estimate_background(img, block))


# ---------- Step 4: stain removal ----------
def remove_stains(corrected):
    """Remove small dark stains that are left after the background correction.
    The lines of a letter are thin and a stain is wide. Closing with a kernel that is
    wider than the lines removes the letters and keeps the stains. We divide by it."""
    if settings.STAIN_KERNEL == 0:
        return corrected
    binary = morphology(threshold(sharpen(corrected)))
    height = letter_height(find_shapes(binary, corrected))
    size = int(np.clip(settings.STAIN_KERNEL * height, 11, 151))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    stains = cv2.morphologyEx(cv2.GaussianBlur(corrected, (5, 5), 0), cv2.MORPH_CLOSE, kernel)
    stains = cv2.GaussianBlur(stains, (0, 0), 0.3 * size)
    return divide_background(corrected, stains)


# ---------- Step 5: sharpening and contrast ----------
def sharpen(img, amount=None):
    """Unsharp mask: add the difference between the page and its blurred copy.
    This opens the small holes inside letters like e and a."""
    amount = settings.SHARPEN_AMOUNT if amount is None else amount
    blurred = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1 + amount, blurred, -amount, 0)


def clahe(img, clip=2.0):
    """Local contrast. Used only for the gray reading version."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(img)


# ---------- Step 6: thresholding ----------
def threshold(img, method=None):
    method = method or settings.THRESHOLD
    if method == "global":          # Otsu finds one value for the whole page
        return cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if method == "adaptive mean":
        kind = cv2.ADAPTIVE_THRESH_MEAN_C
    else:
        kind = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    return cv2.adaptiveThreshold(img, 255, kind, cv2.THRESH_BINARY,
                                 settings.ADAPTIVE_BLOCK, settings.ADAPTIVE_C)


# ---------- Step 7: opening and closing ----------
# A 2x2 kernel has no centre pixel. Opposite anchors stop the image from moving.
def opening(img, size):
    kernel = np.ones((size, size), np.uint8)
    img = cv2.erode(img, kernel, anchor=(0, 0))
    return cv2.dilate(img, kernel, anchor=(size - 1, size - 1))


def closing(img, size):
    kernel = np.ones((size, size), np.uint8)
    img = cv2.dilate(img, kernel, anchor=(0, 0))
    return cv2.erode(img, kernel, anchor=(size - 1, size - 1))


def morphology(binary, size=None):
    size = size or settings.MORPH_KERNEL
    text = 255 - binary             # morphology works on white objects
    text = opening(text, size)      # removes tiny spots
    text = closing(text, size)      # fills tiny gaps in letters
    return 255 - text


# ---------- Full pipeline ----------
def restore(gray, noise=None, block=None):
    """Run all steps and return the result of every stage."""
    stages = {"gray": gray}
    stages["denoised"] = remove_noise(gray, noise)
    stages["background"] = estimate_background(stages["denoised"], block)
    stages["corrected"] = divide_background(stages["denoised"], stages["background"])
    stages["clean"] = remove_stains(stages["corrected"])
    stages["sharp"] = sharpen(stages["clean"])
    stages["binary"] = threshold(stages["sharp"])
    stages["morphology"] = morphology(stages["binary"])
    shapes = find_shapes(stages["morphology"], stages["clean"])         # step 8
    stages["shapes"] = shapes
    stages["final"] = remove_pale_shapes(stages["morphology"], shapes)  # step 9
    return stages
