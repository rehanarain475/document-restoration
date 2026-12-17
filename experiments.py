"""Run the experiments of the project and save the tables in results."""
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import settings
from dataset import DAMAGE, DAMAGED_PAGES, OLD_PAGES, load_color, load_pair, make_damaged_pages
from metrics import mse, precision_recall_f1, psnr, ssim
from pipeline import clahe, correct_background, remove_noise, restore, rotate, straighten, threshold, to_gray

RESULTS = Path(__file__).parent / "results"
TUNE = range(1, 6)          # pages used to choose the settings


def test_pages(kind):
    """Pages used for the results: all pages after page 5."""
    return OLD_PAGES[5:] if kind == "old" else DAMAGED_PAGES[5:]


def timed(function, *args, **kwargs):
    """Run a function and also return its time in milliseconds."""
    start = time.perf_counter()
    output = function(*args, **kwargs)
    return output, (time.perf_counter() - start) * 1000


def save(table, name, title):
    table = table.round(3)
    table.to_csv(RESULTS / f"{name}.csv")
    print(f"\n{title}\n{table.to_string()}")


def experiment_1():
    rows = []
    for kind in ["saltpepper", "gaussian"]:
        for method in ["none", "gaussian", "median", "bilateral"]:
            for i in test_pages(kind):
                gt, img = load_pair(kind, i)
                out, ms = timed(remove_noise, img, method)
                rows.append([kind, method, mse(gt, out), psnr(gt, out), ssim(gt, out), ms])
    table = pd.DataFrame(rows, columns=["Noise", "Filter", "MSE", "PSNR", "SSIM", "Time (ms)"])
    save(table.groupby(["Noise", "Filter"], sort=False).mean(),
         "experiment1_noise", "Experiment 1: Noise filters")


def experiment_2():
    methods = {"none": lambda img: img, "hist. equalization": cv2.equalizeHist, "CLAHE": clahe}
    rows = []
    for kind in ["faded", "old"]:
        for name, method in methods.items():
            for i in test_pages(kind):
                gt, img = load_pair(kind, i)
                if kind == "old":
                    img = correct_background(remove_noise(img))
                out, ms = timed(method, img)
                paper, text = out[gt == 255], out[gt == 0]
                rows.append([kind, name, paper.mean() - text.mean(), paper.std(),
                             psnr(gt, threshold(out)), ms])
    table = pd.DataFrame(rows, columns=["Page", "Method", "Text contrast", "Paper variation",
                                        "PSNR after threshold", "Time (ms)"])
    save(table.groupby(["Page", "Method"], sort=False).mean(),
         "experiment2_contrast", "Experiment 2: Histogram equalization vs CLAHE")


def experiment_3():
    rows = []
    for correct in ["no", "yes"]:
        for method in ["global", "adaptive mean", "adaptive gaussian"]:
            for kind in ["blur", "uneven", "old"]:
                for i in test_pages(kind):
                    gt, img = load_pair(kind, i)
                    if correct == "yes":
                        img = correct_background(img)
                    rows.append([correct, method, f"PSNR {kind}", psnr(gt, threshold(img, method))])
    table = pd.DataFrame(rows, columns=["Background corrected", "Method", "Page", "PSNR"])
    save(table.pivot_table(index=["Background corrected", "Method"], columns="Page",
                           values="PSNR", sort=False),
         "experiment3_threshold", "Experiment 3: Global vs adaptive thresholding")


def experiment_4():
    rows = []
    for kind in ["old"] + DAMAGE:
        for i in test_pages(kind):
            gt, img = load_pair(kind, i)
            stages, ms = timed(restore, img)
            final = stages["final"]
            simple = threshold(img)
            rows.append([kind] + [measure(gt, page) for measure in (mse, psnr, ssim)
                                  for page in (img, simple, final)] + [*precision_recall_f1(gt, final), ms])
    names = [f"{m} {v}" for m in ["MSE", "PSNR", "SSIM"] for v in ["input", "global", "pipeline"]]
    table = pd.DataFrame(rows, columns=["Page"] + names + ["Precision", "Recall", "F1", "Time (ms)"])
    save(table.groupby("Page", sort=False).mean(),
         "experiment4_pipeline", "Experiment 4: Full pipeline")


def experiment_5():
    rows = []
    for channel in ["gray", "lab", "hsv"]:
        for i in test_pages("old"):
            gt, _ = load_pair("old", i)
            final = restore(to_gray(load_color(i), channel))["final"]
            rows.append([channel, psnr(gt, final), precision_recall_f1(gt, final)[2]])
    table = pd.DataFrame(rows, columns=["Channel", "PSNR", "F1"])
    save(table.groupby("Channel", sort=False).mean(),
         "experiment5_color", "Experiment 5: Color channels on old pages")


def experiment_6():
    """Choose the settings on pages 1 to 5. Change one setting at a time."""
    tests = {"NOISE_FILTER": ["none", "gaussian", "median"], "NOISE_KERNEL": [3, 5, 7], "BLOCK_SIZE": [20, 40, 80, 160],
             "PAPER_PERCENTILE": [50, 70, 90], "STAIN_KERNEL": [0, 0.4, 0.6, 0.8, 1.1],
             "SHARPEN_AMOUNT": [0, 0.5, 1, 1.5],
             "MORPH_KERNEL": [1, 2, 3, 4],
             "PALE_LIMIT": [0.1, 0.2, 0.3, 0.4, 1.0]}
    rows = []
    for name, values in tests.items():
        original = getattr(settings, name)
        for value in values:
            setattr(settings, name, value)
            row = [name, str(value)]
            for kind in ["old", "saltpepper", "uneven"]:
                pairs = [load_pair(kind, i) for i in TUNE]
                row.append(np.mean([psnr(gt, restore(img)["final"]) for gt, img in pairs]))
            rows.append(row)
        setattr(settings, name, original)
    table = pd.DataFrame(rows, columns=["Setting", "Value", "PSNR old", "PSNR saltpepper", "PSNR uneven"])
    save(table.set_index(["Setting", "Value"]), "experiment6_settings", "Experiment 6: Choosing the settings (pages 1 to 5)")


def hard_cases(gt):
    """Make difficult pages from a clean page."""
    motion = np.zeros((9, 9))
    motion[4] = 1 / 9                   # camera moved sideways
    dots = gt.copy()
    r = np.random.rand(*gt.shape)
    dots[r < 0.1] = 0
    dots[r > 0.9] = 255
    grain = np.random.normal(0, 3, gt.shape)
    return {"very low light": np.clip(10 + gt * 0.12 + grain, 0, 255).astype(np.uint8),
            "motion blur": cv2.filter2D(gt, -1, motion),
            "20% noise dots": dots}


def experiment_7():
    np.random.seed(2)
    rows = []
    for i in test_pages("damaged"):
        gt, _ = load_pair("old", i)
        for name, img in hard_cases(gt).items():
            final = restore(img)["final"]
            rows.append([name, psnr(gt, threshold(img, "global")), psnr(gt, final), *precision_recall_f1(gt, final)])
        # rotated page, without and with the rotation step
        tilted = rotate(gt, 3)
        for name, img in [("rotated 3 degrees", tilted), ("rotated, then straightened", straighten(tilted)[0])]:
            final = restore(img)["final"]
            rows.append([name, psnr(gt, threshold(img, "global")), psnr(gt, final), *precision_recall_f1(gt, final)])
    table = pd.DataFrame(rows, columns=["Case", "PSNR global", "PSNR pipeline", "Precision", "Recall", "F1"])
    save(table.groupby("Case", sort=False).mean(), "experiment7_hard_cases", "Experiment 7: Hard cases")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    print("Making the damaged pages...")
    make_damaged_pages()
    experiment_1()
    experiment_2()
    experiment_3()
    experiment_4()
    experiment_5()
    experiment_6()
    experiment_7()
    print("\nTables saved in:", RESULTS)
