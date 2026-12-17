"""Feature extraction with contours.

Every black shape on the page (letter, dot or spot) has one contour.
We measure each shape and use the measurements to separate ink from marks.
"""
import cv2
import numpy as np

import settings


def find_shapes(binary, corrected):
    """Find all shapes and measure their features."""
    text = 255 - binary
    contours, _ = cv2.findContours(text, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    shapes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1, offset=(-x, -y))
        ink = (mask > 0) & (text[y:y + h, x:x + w] > 0)
        shapes.append({
            "contour": contour, "x": x, "y": y, "width": w, "height": h,
            "area": int(ink.sum()),
            "aspect ratio": w / h,
            "fill": ink.sum() / (w * h),
            "brightness": corrected[y:y + h, x:x + w][ink].mean(),
        })
    mark_pale_shapes(shapes)
    return shapes


def letter_height(shapes):
    """Normal letter height. Bigger shapes count more, so small dots do not matter."""
    if not shapes:
        return 0
    heights = np.array([s["height"] for s in shapes])
    weights = np.array([s["height"] * s["width"] for s in shapes])
    order = np.argsort(heights)
    total = np.cumsum(weights[order])
    return int(heights[order][np.searchsorted(total, total[-1] / 2)])


def mark_pale_shapes(shapes):
    """Real ink is dark. Text from the back of the page and light stains are paler."""
    if not shapes:
        return
    height = letter_height(shapes)
    ink = np.median([s["brightness"] for s in shapes if s["height"] >= height / 2])
    limit = ink + settings.PALE_LIMIT * (255 - ink)
    for s in shapes:
        s["pale"] = s["brightness"] > limit


def remove_pale_shapes(binary, shapes):
    final = binary.copy()
    for s in shapes:
        if s["pale"]:
            cv2.drawContours(final, [s["contour"]], -1, 255, -1)
    return final


def draw_shapes(binary, shapes):
    """Green box = kept, red box = removed."""
    picture = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    for s in shapes:
        color = (220, 0, 0) if s["pale"] else (0, 150, 0)
        corner = (s["x"] + s["width"], s["y"] + s["height"])
        cv2.rectangle(picture, (s["x"], s["y"]), corner, color, 2)
    return picture


def summary(stages):
    shapes = stages["shapes"]
    kept = [s for s in shapes if not s["pale"]]
    return {
        "Shapes found": len(shapes),
        "Shapes kept as ink": len(kept),
        "Pale marks removed": len(shapes) - len(kept),
        "Normal letter height (pixels)": letter_height(kept),
    }
