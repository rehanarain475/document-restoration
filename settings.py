"""All values that can be changed. Change a value, save, and run main.py again."""

COLOR_CHANNEL = "gray"        # "gray", "lab" (L channel) or "hsv" (V channel)

NOISE_FILTER = "median"       # "median", "gaussian", "bilateral" or "none"
NOISE_KERNEL = 3              # odd number: 3, 5, 7

BLOCK_SIZE = 40               # block size of the background correction
PAPER_PERCENTILE = 90         # bright value in a block that is taken as paper

THRESHOLD = "global"          # "global", "adaptive mean" or "adaptive gaussian"
ADAPTIVE_BLOCK = 101          # odd number, only for adaptive methods
ADAPTIVE_C = 25               # only for adaptive methods

MORPH_KERNEL = 2              # size of the opening and closing kernel

PALE_LIMIT = 0.3              # shapes this much lighter than the ink are removed (0 to 1)
