"""Run the experiments of the project and save the tables in results."""
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import settings
from dataset import DAMAGE, load_color, load_pair, make_damaged_pages
from metrics import mse, precision_recall_f1, psnr, ssim
from pipeline import clahe, correct_background, remove_noise, restore, rotate, straighten, threshold, to_gray

RESULTS = Path(__file__).parent / "results"
TUNE = range(1, 6)          # pages used to choose the settings
TEST = range(6, 14)         # pages used for the results


def timed(function, *args, **kwargs):
    """Run a function and also return its time in milliseconds."""
    start = time.perf_counter()
    output = function(*args, **kwargs)
    return output, (time.perf_counter() - start) * 1000


def save(table, name, title):
    table = table.round(3)
    table.to_csv(RESULTS / f"{name}.csv")
    print(f"\n{title}\n{table.to_string()}")


def choose_settings():
    rows = []
    for noise in ["none", "gaussian", "median"]:
        for block in [20, 40, 80]:
            old = [psnr(gt, restore(img, noise, block)["final"])
                   for gt, img in (load_pair("old", i) for i in TUNE)]
            damaged = [psnr(gt, restore(img, noise, block)["final"])
                       for gt, img in (load_pair(k, i) for i in TUNE for k in DAMAGE)]
            rows.append([noise, block, np.mean(old), np.mean(damaged)])
    table = pd.DataFrame(rows, columns=["Filter", "Block", "PSNR old", "PSNR damaged"])
    table["Average"] = (table["PSNR old"] + table["PSNR damaged"]) / 2
    save(table.set_index(["Filter", "Block"]), "settings", "Choosing the settings (pages 1 to 5)")


def experiment_1():
    rows = []
    for kind in ["saltpepper", "gaussian"]:
        for method in ["none", "gaussian", "median", "bilateral"]:
            for i in TEST:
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
            for i in TEST:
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


def threshold_input(kind, i, correct):
    gt, img = load_pair(kind, i)
    return gt, correct_background(img) if correct else img


def best_C(method, correct):
    """Choose the C value of adaptive thresholding on pages 1 to 5."""
    scores = {}
    for C in [5, 15, 25, 35, 45]:
        pairs = [threshold_input(k, i, correct) for k in ["uneven", "old"] for i in TUNE]
        scores[C] = np.mean([psnr(gt, threshold(img, method, C=C)) for gt, img in pairs])
    return max(scores, key=scores.get)


def experiment_3():
    rows = []
    for correct in [False, True]:
        for method in ["global", "adaptive mean", "adaptive gaussian"]:
            C = 0 if method == "global" else best_C(method, correct)
            for i in TEST:
                row = ["yes" if correct else "no", method]
                for kind in ["blur", "uneven", "old"]:
                    gt, img = threshold_input(kind, i, correct)
                    out, ms = timed(threshold, img, method, C=C)
                    row.append(psnr(gt, out))
                rows.append(row + [ms])
    table = pd.DataFrame(rows, columns=["Background corrected", "Method", "PSNR even light",
                                        "PSNR uneven light", "PSNR old pages", "Time (ms)"])
    save(table.groupby(["Background corrected", "Method"], sort=False).mean(),
         "experiment3_threshold", "Experiment 3: Global vs adaptive thresholding")


def experiment_4():
    rows = []
    for kind in ["old"] + DAMAGE:
        for i in TEST:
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
        for i in TEST:
            gt, _ = load_pair("old", i)
            final = restore(to_gray(load_color(i), channel))["final"]
            rows.append([channel, psnr(gt, final), precision_recall_f1(gt, final)[2]])
    table = pd.DataFrame(rows, columns=["Channel", "PSNR", "F1"])
    save(table.groupby("Channel", sort=False).mean(),
         "experiment5_color", "Experiment 5: Color channels on old pages")


def experiment_6():
    """Change one setting at a time and keep the others the same."""
    tests = {"NOISE_KERNEL": [3, 5, 7], "BLOCK_SIZE": [20, 40, 80, 160],
             "PAPER_PERCENTILE": [50, 70, 90], "MORPH_KERNEL": [1, 2, 3, 4],
             "PALE_LIMIT": [0.1, 0.2, 0.3, 0.4, 1.0]}
    rows = []
    for name, values in tests.items():
        original = getattr(settings, name)
        for value in values:
            setattr(settings, name, value)
            row = [name, str(value)]
            for kind in ["old", "saltpepper", "uneven"]:
                pairs = [load_pair(kind, i) for i in TEST]
                row.append(np.mean([psnr(gt, restore(img)["final"]) for gt, img in pairs]))
            rows.append(row)
        setattr(settings, name, original)
    table = pd.DataFrame(rows, columns=["Setting", "Value", "PSNR old", "PSNR saltpepper", "PSNR uneven"])
    save(table.set_index(["Setting", "Value"]), "experiment6_settings", "Experiment 6: Changing the settings")


def hard_cases(gt):
    """Make difficult pages from a clean page."""
    motion = np.zeros((9, 9))
    motion[4] = 1 / 9                   # camera moved sideways
    dots = gt.copy()
    r = np.random.rand(*gt.shape)
    dots[r < 0.1] = 0
    dots[r > 0.9] = 255
    grain = np.random.normal(0, 3, gt.shape)
    covered = gt.copy()
    h, w = gt.shape
    covered[h // 3:h // 2, w // 3:w // 2] = 90      # something lies on the page
    return {"very low light": np.clip(10 + gt * 0.12 + grain, 0, 255).astype(np.uint8),
            "motion blur": cv2.filter2D(gt, -1, motion),
            "20% noise dots": dots,
            "covered part": covered}


def experiment_7():
    np.random.seed(2)
    rows = []
    for i in TEST:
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
    choose_settings()
    experiment_1()
    experiment_2()
    experiment_3()
    experiment_4()
    experiment_5()
    experiment_6()
    experiment_7()
    print("\nTables saved in:", RESULTS)
