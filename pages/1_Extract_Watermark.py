"""Standalone Streamlit page for non-blind watermark extraction."""

from __future__ import annotations

import streamlit as st

from src.algorithms.dct import DCTWatermark
from src.components.metrics_card import render_metrics_panel
from src.utils.image_ops import image_to_png_bytes, load_image
from src.utils.metrics import quality_metrics


st.set_page_config(page_title="IZLAB · Watermark Extraction", layout="wide")
with open("assets/style.css", encoding="utf-8") as style_file:
    st.markdown(f"<style>{style_file.read()}</style>", unsafe_allow_html=True)

st.markdown(
    """
    <section class="hero">
      <div>
        <div class="hero__eyebrow">Independent extraction station</div>
        <h1 class="hero__title">Recover the watermark</h1>
        <div class="hero__note">Compare DCT coefficient differences between the original cover and candidate image to recover the hidden mark.</div>
      </div>
      <div class="hero__badge">Non-blind extraction</div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.info("This experiment requires the original cover image. Make sure all three files belong to the same experiment.")

first, second, third = st.columns(3)
with first:
    original_upload = st.file_uploader(
        "Original cover", type=["png", "jpg", "jpeg", "bmp"]
    )
with second:
    candidate_upload = st.file_uploader(
        "Watermarked or attacked image", type=["png", "jpg", "jpeg", "bmp"]
    )
with third:
    watermark_upload = st.file_uploader(
        "Reference watermark", type=["png", "jpg", "jpeg", "bmp"]
    )

if original_upload and candidate_upload and watermark_upload:
    # All inputs are normalized to grayscale by ``load_image`` so the numerical
    # core receives the same representation as the main embedding workflow.
    original = load_image(original_upload)
    candidate = load_image(candidate_upload)
    watermark = load_image(watermark_upload)
    if original.shape != candidate.shape:
        st.error("The original and candidate images must have the same dimensions.")
    elif st.button("Extract DCT watermark", type="primary", use_container_width=True):
        # The original image supplies the reference coefficient for each block.
        algorithm = DCTWatermark()
        prepared = algorithm.prepare_watermark(watermark, original)
        target = algorithm.expand_bits(prepared, watermark.shape)
        recovered, confidence = algorithm.extract(
            original, candidate, output_shape=watermark.shape
        )
        left, right = st.columns(2)
        with left:
            st.image(target, caption="Embedded watermark target")
        with right:
            st.image(recovered, caption="Recovered watermark")
        render_metrics_panel(quality_metrics(target, recovered), prefix="Watermark ")
        st.download_button(
            "Download recovered watermark",
            image_to_png_bytes(recovered),
            file_name="recovered_watermark.png",
            mime="image/png",
            use_container_width=True,
        )
