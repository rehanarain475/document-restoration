# Old Document Image Restoration

This project cleans old printed pages that have stains, shadows, noise or faded text.
It uses digital image processing only (Python, OpenCV and NumPy), without machine learning.

**Group:** Muhammad Rehan (01-134232-251), Malik Farhan Saleem (01-134232-248)
**Course:** CEN 444 Digital Image Processing Lab, BSCS 7A, Bahria University Islamabad (H-11 Campus)

![Stages](results/old_08_stages.png)

## Install (only once)
    pip install -r requirements.txt

## Run
    python -m streamlit run app.py          open the web page
    python main.py                          select an image
    python main.py data/old/old_08.png      or give the path
    python experiments.py                   run all experiments

Put your own photos in `data/real`. All outputs are saved in `results`.

## Pipeline
1. Grayscale, enlarge pages with small letters, rotation correction
2. Noise removal (Gaussian filter)
3. Background correction (our own NumPy algorithm)
4. Stain removal: closing removes the letters and keeps the stains, then we divide by it
5. Sharpening (CLAHE is used only for the gray reading version)
6. Global (Otsu) threshold
7. Opening and closing
8. Contours: measure size and brightness of every mark
9. Remove pale marks, such as text from the back of the page

## Files
| File | Work |
|---|---|
| `main.py` | Restores one page and shows every stage |
| `app.py` | Web page: upload a page, see all stages, download the result |
| `settings.py` | All values that can be changed |
| `pipeline.py` | Image processing steps |
| `features.py` | Contour features |
| `metrics.py` | MSE, PSNR, SSIM, precision, recall and F1 |
| `dataset.py` | Loads the pages and makes the damaged pages |
| `experiments.py` | Compares methods and settings |

## Results (average PSNR in dB)
Settings were chosen on pages 1 to 5. These results are from the other pages.

| Page type | Simple threshold | Our pipeline |
|---|---|---|
| Real old pages (22) | 15.4 | 17.4 |
| Salt and pepper noise | 16.9 | 25.6 |
| Gaussian noise | 15.5 | 23.9 |
| Uneven light | 4.4 | 28.7 |
| Faded | 27.0 | 27.3 |
| Blurred | 18.5 | 21.5 |

## Dataset (92 test images)
- **27 real old printed pages** with ground truth from DIBCO 2009, 2011, 2013 and 2017
  (Document Image Binarization Contest). Handwritten and repeated pages are not used.
- **65 damaged pages** made by us: clean versions of pages 1 to 13, damaged in 5 ways.
  Run `experiments.py` to make them.
