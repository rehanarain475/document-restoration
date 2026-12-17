"""Load the test pages and make the damaged pages."""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).parent / "data"
OLD_PAGES = range(1, 28)        # 27 real old pages from DIBCO 2009, 2011, 2013 and 2017
DAMAGED_PAGES = range(1, 14)    # clean versions of pages 1 to 13 are damaged by us
DAMAGE = ["saltpepper", "gaussian", "faded", "blur", "uneven"]


def load(path, mode=cv2.IMREAD_GRAYSCALE):
    img = cv2.imdecode(np.fromfile(path, np.uint8), mode)
    if img is None:
        raise ValueError(f"Cannot open {path}")
    return img


def load_pair(kind, i):
    """Return the clean page and the test page."""
    gt = load(DATA / "gt" / f"gt_{i:02d}.png")
    folder = "old" if kind == "old" else "degraded"
    return gt, load(DATA / folder / f"{kind}_{i:02d}.png")


def load_color(i):
    """Return an old page in color."""
    return load(DATA / "old" / f"old_{i:02d}.png", cv2.IMREAD_COLOR)


def make_damaged_pages():
    """Damage every clean page in 5 ways (13 x 5 = 65 images)."""
    (DATA / "degraded").mkdir(exist_ok=True)
    np.random.seed(1)       # same random noise every time
    for i in DAMAGED_PAGES:
        clean = load(DATA / "gt" / f"gt_{i:02d}.png")
        h, w = clean.shape

        # a real scan is never perfect, so add slight softness and light grain
        scan = cv2.GaussianBlur(clean, (3, 3), 0)
        scan = np.clip(scan + np.random.normal(0, 6, (h, w)), 0, 255)

        saltpepper = scan.copy()                    # black and white dots
        r = np.random.rand(h, w)
        saltpepper[r < 0.02] = 0
        saltpepper[r > 0.98] = 255

        gaussian = scan + np.random.normal(0, 50, (h, w))               # grainy noise
        faded = 140 + scan * 0.3 + np.random.normal(0, 6, (h, w))       # low contrast
        blur = cv2.GaussianBlur(scan, (7, 7), 0)                        # blurred text
        uneven = (60 + scan * 0.7) * np.linspace(1.0, 0.4, w)           # dark right side

        for name, img in zip(DAMAGE, [saltpepper, gaussian, faded, blur, uneven]):
            img = np.clip(img, 0, 255).astype(np.uint8)
            cv2.imencode(".png", img)[1].tofile(DATA / "degraded" / f"{name}_{i:02d}.png")


if __name__ == "__main__":
    make_damaged_pages()
    print("Damaged pages saved in data/degraded")
