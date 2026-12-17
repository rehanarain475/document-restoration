"""Restore one old printed page and show every stage.

Run this file and select an image, or give the path in the terminal:
    py main.py data/old/old_08.png
"""
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from features import draw_shapes, summary
from pipeline import clahe, resize_if_needed, restore, straighten, to_gray

RESULTS = Path(__file__).parent / "results"


def select_image():
    """Open a window to choose an image."""
    from tkinter import Tk, filedialog
    window = Tk()
    window.withdraw()
    window.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select an old printed page",
        initialdir=Path(__file__).parent / "data",
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
    window.destroy()
    return path


def restore_document(path):
    """Read a page, run the pipeline and save the results."""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"This file is not an image: {path}")

    gray, angle = straighten(resize_if_needed(to_gray(img)))
    stages = restore(gray)
    enhanced = clahe(stages["corrected"], clip=1.0)     # gray version for reading

    RESULTS.mkdir(exist_ok=True)
    name = Path(path).stem
    for label, page in [("enhanced", enhanced), ("restored", stages["final"])]:
        cv2.imencode(".png", page)[1].tofile(RESULTS / f"{name}_{label}.png")

    print("Rotation corrected:", angle, "degrees")
    for feature, value in summary(stages).items():
        print(f"{feature}: {value}")

    figure = draw_stages(img, stages, enhanced)
    figure.savefig(RESULTS / f"{name}_stages.png", dpi=130)
    print("Saved in:", RESULTS)


def draw_stages(img, stages, enhanced):
    boxes = draw_shapes(stages["morphology"], stages["shapes"])
    pages = [("1. Original", cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
             ("2. Grayscale and straight", stages["gray"]),
             ("3. Noise removed", stages["denoised"]),
             ("4. Estimated background", stages["background"]),
             ("5. Background corrected", stages["corrected"]),
             ("6. Enhanced for reading (CLAHE)", enhanced),
             ("7. Threshold", stages["binary"]),
             ("8. Contours (red = removed)", boxes),
             ("9. Restored page", stages["final"])]
    h, w = img.shape[:2]
    height = min(max(15 * h / w + 1.2, 5), 9)
    figure = plt.figure("Old Document Restoration", figsize=(15, height))
    for i, (title, page) in enumerate(pages):
        plt.subplot(3, 3, i + 1)
        plt.imshow(page, cmap="gray", vmin=0, vmax=255)
        plt.title(title)
        plt.axis("off")
    plt.tight_layout()
    return figure


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else select_image()
    if not path:
        sys.exit("No image selected.")
    if not Path(path).is_file():
        sys.exit(f"File not found: {path}")
    restore_document(path)
    plt.show()
