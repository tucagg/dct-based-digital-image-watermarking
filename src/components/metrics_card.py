import math

import streamlit as st


def render_metrics_panel(metrics, prefix=""):
    first, second, third = st.columns(3)
    with first:
        st.metric(f"{prefix}MSE", f"{metrics.get('mse', 0.0):.4f}")
    with second:
        psnr = metrics.get("psnr", 0.0)
        st.metric(f"{prefix}PSNR", "∞ dB" if math.isinf(psnr) else f"{psnr:.2f} dB")
    with third:
        st.metric(f"{prefix}BER", f"{metrics.get('ber', 0.0) * 100:.2f}%")
