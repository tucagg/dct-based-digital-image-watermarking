"""Streamlit interface for the IZLAB watermarking and robustness workflow.

The UI intentionally keeps orchestration separate from the numerical core. DCT
embedding lives in ``src.algorithms.dct`` and attack implementations live in
``src.attacks``, which keeps both modules reusable from scripts and tests.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.algorithms.dct import DCTWatermark
from src.attacks import (
    ATTACK_LABELS,
    apply_attack,
    attack_description,
    default_attack_suite,
)
from src.components.metrics_card import render_metrics_panel
from src.utils.image_ops import difference_map, image_to_png_bytes, load_image
from src.utils.metrics import quality_metrics
from src.utils.state_manager import (
    get_state,
    init_state,
    mark_step_completed,
    reset_state,
    set_state,
    set_step,
)


st.set_page_config(page_title="IZLAB · Home", layout="wide")
with open("assets/style.css", encoding="utf-8") as style_file:
    st.markdown(f"<style>{style_file.read()}</style>", unsafe_allow_html=True)

init_state()


def go_to(step: int):
    """Persist a workflow step and ask Streamlit to redraw the page."""
    set_step(step)
    st.rerun()


def evaluate_attack(name: str, params: dict) -> dict:
    """Apply one attack and collect every artifact needed by the results view."""
    original = get_state("original_image")
    watermarked = get_state("watermarked_image")
    watermark = get_state("watermark_image")
    strength = get_state("embedding_strength")
    algorithm = DCTWatermark(strength=strength)
    attacked = apply_attack(name, watermarked, **params)
    recovered, confidence = algorithm.extract(
        original, attacked, output_shape=watermark.shape
    )
    target = algorithm.expand_bits(get_state("prepared_watermark"), watermark.shape)
    return {
        "name": name,
        "params": params,
        "description": attack_description(name, params),
        "attacked": attacked,
        "recovered": recovered,
        "confidence": confidence,
        "image_metrics": quality_metrics(original, attacked),
        "watermark_metrics": quality_metrics(target, recovered),
    }


step = get_state("current_step", 1)
section_names = {
    1: "Input Setup",
    2: "DCT Embedding",
    3: "Robustness Testing",
    4: "Results Dashboard",
}

with st.sidebar:
    st.markdown(
        """
        <div class="lab-brand">
          <div class="lab-brand__row">
            <div class="lab-brand__mark">IZ</div>
            <div class="lab-brand__name">IZLAB</div>
          </div>
          <div class="lab-brand__tag">Digital watermark<br>robustness lab</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    selected_section = st.radio(
        "Experiment workflow",
        options=list(section_names),
        index=step - 1,
        format_func=lambda item: f"0{item}  {section_names[item]}",
        label_visibility="collapsed",
    )
    completed_count = len(get_state("completed_steps", []))
    experiment_count = len(get_state("attack_results", {}))
    st.markdown(
        f"""
        <div class="side-status">
          <div class="side-status__line"><span>Progress</span><b>{min(step, 4)}/4</b></div>
          <div class="progress-track"><span style="width:{min(step, 4) * 25}%"></span></div>
          <div class="side-status__line"><span>Completed</span><b>{completed_count}</b></div>
          <div class="side-status__line"><span>Experiment results</span><b>{experiment_count}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("8×8 DCT  ·  MSE  ·  PSNR  ·  BER")
    if selected_section != step:
        set_step(selected_section)
        st.rerun()

st.markdown(
    f"""
    <section class="hero">
      <div>
        <div class="hero__eyebrow">Image processing experiment / 0{step}</div>
        <h1 class="hero__title">{section_names[step]}</h1>
        <div class="hero__note">Hide a watermark in the frequency domain, apply controlled image-processing attacks, and evaluate the recovered mark with objective metrics.</div>
      </div>
      <div class="hero__badge">DCT-based · non-blind</div>
    </section>
    """,
    unsafe_allow_html=True,
)

if step == 1:
    st.markdown('<div class="section-kicker">Experiment Setup</div>', unsafe_allow_html=True)
    st.header("Set up an experiment with two images")
    st.markdown(
        """
        <div class="method-strip">
          <div><strong>Cover image</strong>The host image that carries the watermark</div>
          <div><strong>Watermark</strong>A binary mark distributed across the blocks</div>
          <div><strong>Embedding capacity</strong>One watermark bit per complete 8×8 block</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cover_col, watermark_col = st.columns(2)
    with cover_col:
        cover_upload = st.file_uploader(
            "Cover image", type=["png", "jpg", "jpeg", "bmp"], key="cover_upload"
        )
        if cover_upload is not None:
            cover = load_image(cover_upload)
            set_state("original_image", cover)
            st.image(cover, caption=f"Cover · {cover.shape[1]}×{cover.shape[0]} pixels")

    with watermark_col:
        watermark_upload = st.file_uploader(
            "Watermark image", type=["png", "jpg", "jpeg", "bmp"], key="watermark_upload"
        )
        if watermark_upload is not None:
            watermark = load_image(watermark_upload)
            set_state("watermark_image", watermark)
            st.image(watermark, caption=f"Watermark · {watermark.shape[1]}×{watermark.shape[0]} pixels")

    cover = get_state("original_image")
    watermark = get_state("watermark_image")
    if cover is not None:
        rows, cols = DCTWatermark.capacity_shape(cover)
        st.markdown(
            f"""
            <div class="kpi-grid">
              <div class="kpi-card"><div class="kpi-card__label">Width</div><div class="kpi-card__value">{cover.shape[1]}</div><div class="kpi-card__meta">pixels</div></div>
              <div class="kpi-card"><div class="kpi-card__label">Height</div><div class="kpi-card__value">{cover.shape[0]}</div><div class="kpi-card__meta">pixels</div></div>
              <div class="kpi-card"><div class="kpi-card__label">DCT blocks</div><div class="kpi-card__value">{rows * cols}</div><div class="kpi-card__meta">8×8 blocks</div></div>
              <div class="kpi-card"><div class="kpi-card__label">Color space</div><div class="kpi-card__value">L</div><div class="kpi-card__meta">grayscale</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        capacity_message = (
            f"{rows}×{cols} complete DCT blocks can carry {rows * cols} binary watermark samples."
        )
        if watermark is not None and rows > 0 and cols > 0:
            watermark_height, watermark_width = watermark.shape
            watermark_ratio = watermark_width / watermark_height
            capacity_ratio = cols / rows
            ratio_changes = not math.isclose(
                watermark_ratio, capacity_ratio, rel_tol=1e-3
            )
            shrinks = rows < watermark_height or cols < watermark_width
            if shrinks or ratio_changes:
                capacity_message += (
                    f" The watermark will be resized to {rows}×{cols} blocks and may lose "
                    "detail or become distorted."
                )
        st.info(capacity_message)
        if min(cover.shape) < 8:
            st.error("The cover image must be at least 8×8 pixels.")

    if cover is not None and watermark is not None and min(cover.shape) >= 8:
        if st.button("Continue to embedding", type="primary", use_container_width=True):
            mark_step_completed(1)
            go_to(2)

elif step == 2:
    st.markdown('<div class="section-kicker">Frequency Domain</div>', unsafe_allow_html=True)
    st.header("Embed the watermark in block coefficients")
    original = get_state("original_image")
    watermark = get_state("watermark_image")
    if original is None or watermark is None:
        st.warning("Select a cover image and a watermark first.")
        if st.button("Return to input setup"):
            go_to(1)
        st.stop()

    strength = st.slider(
        "DCT coefficient modification strength",
        min_value=4.0,
        max_value=80.0,
        value=float(get_state("embedding_strength", 24.0)),
        step=2.0,
        help="Higher values can improve robustness but may also increase image distortion.",
    )
    set_state("embedding_strength", strength)
    algorithm = DCTWatermark(strength=strength)
    preview_bits = algorithm.prepare_watermark(watermark, original)
    preview = algorithm.expand_bits(preview_bits, watermark.shape)

    first, second = st.columns(2)
    with first:
        st.image(watermark, caption="Uploaded grayscale watermark")
    with second:
        st.image(preview, caption="Binary watermark represented by the DCT blocks")

    if st.button("Embed watermark in image", type="primary", use_container_width=True):
        with st.spinner("Applying block DCT and inverse DCT..."):
            watermarked, prepared = algorithm.embed(original, watermark)
            recovered, _ = algorithm.extract(
                original, watermarked, output_shape=watermark.shape
            )
            target = algorithm.expand_bits(prepared, watermark.shape)
            set_state("watermarked_image", watermarked)
            set_state("prepared_watermark", prepared)
            set_state("embedding_metrics", quality_metrics(original, watermarked))
            set_state("clean_recovered", recovered)
            set_state("clean_watermark_metrics", quality_metrics(target, recovered))
            set_state("attack_results", {})
        st.success("Watermark embedded and verified with clean extraction.")

    watermarked = get_state("watermarked_image")
    if watermarked is not None:
        embedding_metrics = get_state("embedding_metrics")
        clean_metrics = get_state("clean_watermark_metrics")
        cover_psnr = embedding_metrics.get("psnr", 0.0)
        clean_psnr = clean_metrics.get("psnr", 0.0)
        st.markdown(
            f"""
            <div class="kpi-grid">
              <div class="kpi-card"><div class="kpi-card__label">Embedding strength</div><div class="kpi-card__value">{strength:.0f}</div><div class="kpi-card__meta">DCT coefficient</div></div>
              <div class="kpi-card"><div class="kpi-card__label">Cover PSNR</div><div class="kpi-card__value">{cover_psnr:.1f}</div><div class="kpi-card__meta">dB</div></div>
              <div class="kpi-card"><div class="kpi-card__label">Cover MSE</div><div class="kpi-card__value">{embedding_metrics.get('mse', 0.0):.2f}</div><div class="kpi-card__meta">mean error</div></div>
              <div class="kpi-card"><div class="kpi-card__label">Clean extraction</div><div class="kpi-card__value">{'∞' if math.isinf(clean_psnr) else f'{clean_psnr:.1f}'}</div><div class="kpi-card__meta">PSNR dB</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        left, right = st.columns(2)
        with left:
            st.image(original, caption="Original cover")
        with right:
            st.image(watermarked, caption="Watermarked image")
        st.subheader("Cover image quality")
        render_metrics_panel(get_state("embedding_metrics"))
        st.subheader("Watermark extraction without an attack")
        clean_a, clean_b = st.columns(2)
        with clean_a:
            st.image(
                algorithm.expand_bits(get_state("prepared_watermark"), watermark.shape),
                caption="Embedded watermark target",
            )
        with clean_b:
            st.image(get_state("clean_recovered"), caption="Recovered watermark")
        render_metrics_panel(get_state("clean_watermark_metrics"), prefix="Watermark ")
        st.download_button(
            "Download watermarked PNG",
            image_to_png_bytes(watermarked),
            file_name="dct_watermarked.png",
            mime="image/png",
            use_container_width=True,
        )

    back, next_col = st.columns(2)
    with back:
        if st.button("Back to inputs", use_container_width=True):
            go_to(1)
    with next_col:
        if watermarked is not None and st.button(
            "Continue to robustness tests", type="primary", use_container_width=True
        ):
            mark_step_completed(2)
            go_to(3)

elif step == 3:
    st.markdown('<div class="section-kicker">Controlled Attacks</div>', unsafe_allow_html=True)
    st.header("Test the watermark against attack scenarios")
    st.markdown(
        """
        <div class="method-strip">
          <div><strong>Compression effects</strong>Test frequency coefficients under JPEG quality loss</div>
          <div><strong>Noise effects</strong>Compare Gaussian and salt-and-pepper noise</div>
          <div><strong>Filtering effects</strong>Measure Gaussian, median, and subsampling attacks</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if get_state("watermarked_image") is None:
        st.warning("Embed a watermark first.")
        if st.button("Return to embedding"):
            go_to(2)
        st.stop()

    label_to_name = {label: name for name, label in ATTACK_LABELS.items()}
    selected_label = st.selectbox("Attack type", list(label_to_name))
    selected_name = label_to_name[selected_label]
    params = {}
    if selected_name == "jpeg":
        params["quality"] = st.slider("JPEG quality", 10, 100, 70, 5)
    elif selected_name == "gaussian_noise":
        params["sigma"] = st.slider("Gaussian noise σ", 1.0, 30.0, 10.0, 1.0)
        params["seed"] = 42
    elif selected_name == "salt_pepper":
        params["amount"] = st.slider("Salt-and-pepper amount", 0.005, 0.10, 0.02, 0.005)
        params["seed"] = 42
    elif selected_name == "gaussian_filter":
        params["sigma"] = st.slider("Gaussian filter σ", 0.2, 3.0, 1.0, 0.2)
    elif selected_name == "median_filter":
        params["size"] = st.select_slider("Median filter window size", options=[3, 5, 7], value=3)
    else:
        params["factor"] = st.select_slider("Subsampling factor", options=[2, 3, 4], value=2)

    single_col, suite_col = st.columns(2)
    with single_col:
        if st.button("Run selected attack", type="primary", use_container_width=True):
            result = evaluate_attack(selected_name, params)
            results = dict(get_state("attack_results", {}))
            results[result["description"]] = result
            set_state("attack_results", results)
            st.success("Attack applied and watermark extracted.")
    with suite_col:
        if st.button("Run full attack suite", use_container_width=True):
            results = {}
            progress = st.progress(0.0)
            suite = default_attack_suite()
            for index, (name, suite_params) in enumerate(suite, start=1):
                result = evaluate_attack(name, suite_params)
                results[result["description"]] = result
                progress.progress(index / len(suite))
            set_state("attack_results", results)
            st.success(f"Completed {len(results)} attack experiments.")

    results = get_state("attack_results", {})
    if results:
        st.info(f"{len(results)} experiment results are ready for review.")

    back, next_col = st.columns(2)
    with back:
        if st.button("Return to embedding", use_container_width=True):
            go_to(2)
    with next_col:
        if results and st.button("Open results dashboard", type="primary", use_container_width=True):
            mark_step_completed(3)
            go_to(4)

else:
    st.markdown('<div class="section-kicker">Comparative Results</div>', unsafe_allow_html=True)
    st.header("Compare the impact of attacks on the watermark")
    results = get_state("attack_results", {})
    if not results:
        st.warning("Run at least one attack scenario first.")
        if st.button("Return to robustness tests"):
            go_to(3)
        st.stop()

    rows = []
    for result in results.values():
        rows.append(
            {
                "Attack": result["description"],
                "Image MSE": result["image_metrics"]["mse"],
                "Image PSNR (dB)": result["image_metrics"]["psnr"],
                "Watermark MSE": result["watermark_metrics"]["mse"],
                "Watermark PSNR (dB)": result["watermark_metrics"]["psnr"],
                "Watermark BER (%)": result["watermark_metrics"]["ber"] * 100,
            }
        )
    table = pd.DataFrame(rows)
    watermark_psnr_values = table["Watermark PSNR (dB)"].replace(
        [np.inf, -np.inf], np.nan
    )
    finite_values = watermark_psnr_values.dropna()
    best_psnr = float(finite_values.max()) if not finite_values.empty else float("inf")
    worst_psnr = float(finite_values.min()) if not finite_values.empty else float("inf")
    best_text = "∞" if math.isinf(best_psnr) else f"{best_psnr:.1f}"
    worst_text = "∞" if math.isinf(worst_psnr) else f"{worst_psnr:.1f}"
    clean_cover_psnr = get_state("embedding_metrics", {}).get("psnr", 0.0)
    st.markdown(
        f"""
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-card__label">Total experiments</div><div class="kpi-card__value">{len(results)}</div><div class="kpi-card__meta">scenarios</div></div>
          <div class="kpi-card"><div class="kpi-card__label">Best watermark</div><div class="kpi-card__value">{best_text}</div><div class="kpi-card__meta">PSNR dB</div></div>
          <div class="kpi-card"><div class="kpi-card__label">Lowest watermark</div><div class="kpi-card__value">{worst_text}</div><div class="kpi-card__meta">PSNR dB</div></div>
          <div class="kpi-card"><div class="kpi-card__label">Clean cover</div><div class="kpi-card__value">{clean_cover_psnr:.1f}</div><div class="kpi-card__meta">PSNR dB</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    display_table = table.copy()
    for column in display_table.columns[1:]:
        display_table[column] = display_table[column].map(
            lambda value: "∞" if math.isinf(value) else f"{value:.3f}"
        )
    st.dataframe(display_table, hide_index=True, use_container_width=True)

    finite_plot = table.replace([np.inf, -np.inf], np.nan)
    chart = px.bar(
        finite_plot,
        x="Attack",
        y="Watermark PSNR (dB)",
        title="Recovered watermark PSNR after each attack",
    )
    chart.update_layout(xaxis_tickangle=-35)
    chart.update_traces(marker_color="#55e6d0", marker_line_width=0)
    chart.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14,22,37,.35)",
        font_color="#c9d5e8",
        margin=dict(l=30, r=20, t=60, b=110),
    )
    st.plotly_chart(chart, use_container_width=True)

    ber_chart = px.bar(
        table,
        x="Attack",
        y="Watermark BER (%)",
        title="Watermark bit error rate (BER) after each attack",
    )
    ber_chart.update_layout(xaxis_tickangle=-35)
    ber_chart.update_traces(marker_color="#e89b3c", marker_line_width=0)
    ber_chart.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14,22,37,.35)",
        font_color="#c9d5e8",
        margin=dict(l=30, r=20, t=60, b=110),
    )
    st.plotly_chart(ber_chart, use_container_width=True)

    st.download_button(
        "Download experiment results as CSV",
        table.to_csv(index=False).encode("utf-8-sig"),
        file_name="watermark_experiment_results.csv",
        mime="text/csv",
        use_container_width=True,
    )

    selected = st.selectbox("Inspect details", list(results))
    result = results[selected]
    first, second, third = st.columns(3)
    with first:
        st.image(result["attacked"], caption="Attacked image")
    with second:
        st.image(
            DCTWatermark.expand_bits(
                get_state("prepared_watermark"), get_state("watermark_image").shape
            ),
            caption="Embedded watermark target",
        )
    with third:
        st.image(result["recovered"], caption="Recovered watermark")

    st.subheader("Absolute pixel difference")
    diff = difference_map(get_state("original_image"), result["attacked"])
    diff_figure = px.imshow(diff, color_continuous_scale="hot")
    diff_figure.update_coloraxes(colorbar_title="|pixel difference|")
    diff_figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14,22,37,.35)",
        font_color="#c9d5e8",
    )
    st.plotly_chart(diff_figure, use_container_width=True)

    download_a, download_b = st.columns(2)
    with download_a:
        st.download_button(
            "Download attacked PNG",
            image_to_png_bytes(result["attacked"]),
            file_name="attacked_image.png",
            mime="image/png",
            use_container_width=True,
        )
    with download_b:
        st.download_button(
            "Download recovered watermark",
            image_to_png_bytes(result["recovered"]),
            file_name="recovered_watermark.png",
            mime="image/png",
            use_container_width=True,
        )

    back, restart = st.columns(2)
    with back:
        if st.button("Return to robustness tests", use_container_width=True):
            go_to(3)
    with restart:
        if st.button("Start a new experiment", use_container_width=True):
            reset_state()
            st.rerun()
