"""Centralized Streamlit session-state access for the multi-step workflow."""

import streamlit as st


DEFAULTS = {
    "current_step": 1,
    "original_image": None,
    "watermark_image": None,
    "watermarked_image": None,
    "prepared_watermark": None,
    "embedding_strength": 24.0,
    "embedding_metrics": {},
    "attack_results": {},
    "completed_steps": [],
}


def init_state():
    """Populate missing keys without overwriting an active experiment."""
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, (dict, list)) else value


def set_step(step):
    """Select the visible workflow step."""
    st.session_state.current_step = step


def mark_step_completed(step):
    """Record a completed step once while preserving navigation order."""
    if step not in st.session_state.completed_steps:
        st.session_state.completed_steps.append(step)


def get_state(key, default=None):
    return st.session_state.get(key, default)


def set_state(key, value):
    st.session_state[key] = value


def reset_state():
    """Remove experiment values and restore a clean session."""
    for key in list(DEFAULTS):
        st.session_state.pop(key, None)
    init_state()
