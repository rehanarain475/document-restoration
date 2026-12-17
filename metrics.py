"""Image quality measures. gt = ground truth (the clean page)."""
import numpy as np
from skimage.metrics import structural_similarity


def mse(gt, img):
    """Average squared difference. Lower is better."""
    return np.mean((gt.astype(float) - img.astype(float)) ** 2)


def psnr(gt, img):
    """Higher is better."""
    error = mse(gt, img)
    if error == 0:
        return 60.0     # same images give infinite PSNR, so we use 60
    return 10 * np.log10(255 ** 2 / error)


def ssim(gt, img):
    """Structure similarity. 1 means the same image."""
    return structural_similarity(gt, img, data_range=255)


def precision_recall_f1(gt, img):
    """Compare the text pixels of two black and white pages.
    Precision: how much of our black is real text.
    Recall: how much of the real text we found.
    F1: both together (the same as the Dice score)."""
    real, found = gt == 0, img == 0
    correct = (real & found).sum()
    precision = correct / max(found.sum(), 1)
    recall = correct / max(real.sum(), 1)
    f1 = 2 * correct / max(real.sum() + found.sum(), 1)
    return precision, recall, f1
