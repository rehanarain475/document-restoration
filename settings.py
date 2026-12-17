"""All values that can be changed. Change a value, save, and run main.py again."""

COLOR_CHANNEL = "gray"        # "gray", "lab" (L channel) or "hsv" (V channel)

MIN_LETTER_HEIGHT = 20        # pages with smaller letters are enlarged (in pixels)

NOISE_FILTER = "gaussian"     # "gaussian", "median", "bilateral" or "none"
NOISE_KERNEL = 3              # odd number: 3, 5, 7

BLOCK_SIZE = 40               # block size of the background correction
PAPER_PERCENTILE = 90         # bright value in a block that is taken as paper

STAIN_KERNEL = 0.6            # closing kernel = 0.6 x letter height, 0 = no stain removal

SHARPEN_AMOUNT = 0.5          # 0 = no sharpening, higher = thinner and sharper letters

THRESHOLD = "global"          # "global", "adaptive mean" or "adaptive gaussian"
ADAPTIVE_BLOCK = 101          # odd number, only for adaptive methods
ADAPTIVE_C = 35               # only for adaptive methods

MORPH_KERNEL = 2              # size of the opening and closing kernel

PALE_LIMIT = 0.3              # shapes this much lighter than the ink are removed (0 to 1)
