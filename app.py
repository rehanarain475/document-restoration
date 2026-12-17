"""Simple web page for the project. Run it with:
    python -m streamlit run app.py
"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from features import draw_shapes, summary
from pipeline import clahe, resize_if_needed, restore, straighten, to_gray

EXAMPLES = Path(__file__).parent / "data" / "old"

st.set_page_config(page_title="Old Document Restoration", layout="wide")


def choose_page():
    """Return the name and bytes of the selected page."""
    left, right = st.columns(2)
    file = left.file_uploader("Upload an old printed page", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    names = [p.name for p in sorted(EXAMPLES.glob("*.png"))]
    example = right.selectbox("Or try an example page", names, index=None, placeholder="Choose a page")
    if file:
        return file.name, file.getvalue()
    if example:
        return example, (EXAMPLES / example).read_bytes()
    return None, None


@st.cache_data(show_spinner="Reading the page...", max_entries=5)
def prepare(data):
    """Open the page, resize it and make it straight."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, None, 0
    gray, angle = straighten(resize_if_needed(to_gray(img)))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), gray, angle


def show_result(name, original, stages):
    left, right = st.columns(2)
    left.subheader("Original")
    left.image(original)
    right.subheader("Restored")
    right.image(stages["final"])
    png = cv2.imencode(".png", stages["final"])[1].tobytes()
    right.download_button("Download restored page", png, f"{Path(name).stem}_restored.png", "image/png")


def show_stages(original, stages):
    pages = [("1. Original", original),
             ("2. Grayscale and straight", stages["gray"]),
             ("3. Noise removed", stages["denoised"]),
             ("4. Estimated background", stages["background"].astype(np.uint8)),
             ("5. Background corrected", stages["corrected"]),
             ("6. Stains removed, sharpened", stages["sharp"]),
             ("7. Threshold", stages["binary"]),
             ("8. Contours (red = removed)", draw_shapes(stages["morphology"], stages["shapes"])),
             ("9. Restored page", stages["final"])]
    for start in range(0, 9, 3):
        for column, (title, page) in zip(st.columns(3), pages[start:start + 3]):
            column.markdown(f"**{title}**")
            column.image(page)


st.title("Old Document Restoration")
st.write("Clean old printed pages that have stains, shadows, noise or faded text.")
name, data = choose_page()

if data is None:
    st.info("Upload a page or choose an example to start.")
    st.stop()

original, gray, angle = prepare(data)
if original is None:
    st.error("This file could not be opened as an image. Please try another one.")
    st.stop()

with st.spinner("Restoring the page..."):
    stages = restore(gray)

result, all_stages, reading = st.tabs(["Result", "All stages", "Gray reading version"])
with result:
    show_result(name, original, stages)
with all_stages:
    show_stages(original, stages)
with reading:
    st.write("Page without stains and shadows, with CLAHE. It keeps soft gray details.")
    st.image(clahe(stages["clean"], clip=1.0))

st.subheader("Page details")
details = {"Rotation corrected": f"{angle}°", **summary(stages)}
for column, (label, value) in zip(st.columns(len(details)), details.items()):
    column.metric(label, value)
