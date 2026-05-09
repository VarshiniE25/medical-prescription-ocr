"""
utils/helpers.py
=================
Miscellaneous helper functions for the MedScript AI application.
Covers: CSS loading, file I/O, download helpers, formatting utilities.
"""

import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import streamlit as st

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ─── CSS ─────────────────────────────────────────────────────────────────────

def load_css(css_path: str) -> None:
    """
    Inject a CSS file into the Streamlit app.

    Parameters
    ----------
    css_path : str
        Path to the CSS file relative to project root.
    """
    path = Path(css_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
        logger.debug(f"Loaded CSS from {css_path}.")
    else:
        logger.warning(f"CSS file not found: {css_path}")


# ─── File I/O ────────────────────────────────────────────────────────────────

def save_output(data: Dict[str, Any]) -> Path:
    """
    Persist prescription output JSON to the outputs/ directory.

    Parameters
    ----------
    data : dict
        Structured prescription data.

    Returns
    -------
    Path
        Path to the saved JSON file.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = OUTPUT_DIR / f"prescription_{timestamp}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"Output saved to {filename}.")
    return filename


def generate_download_json(data: Dict[str, Any]) -> bytes:
    """
    Serialise a dict to UTF-8 encoded JSON bytes for Streamlit download.

    Parameters
    ----------
    data : dict
        Data to serialise.

    Returns
    -------
    bytes
        JSON-encoded bytes.
    """
    return json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")


# ─── Formatting ──────────────────────────────────────────────────────────────

def format_processing_time(seconds: float) -> str:
    """
    Format a duration in seconds to a human-readable string.

    Examples
    --------
    >>> format_processing_time(65.3)
    '1m 05.3s'
    >>> format_processing_time(4.21)
    '4.2s'
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}m {secs:04.1f}s"


def get_confidence_color(confidence: str) -> str:
    """
    Map a confidence percentage string to a hex colour for UI badging.

    Parameters
    ----------
    confidence : str
        Confidence string such as '85%' or 'N/A'.

    Returns
    -------
    str
        CSS hex colour string.
    """
    try:
        pct = float(str(confidence).strip("%"))
    except (ValueError, TypeError):
        return "#808080"  # Grey for N/A

    if pct >= 80:
        return "#2ecc71"   # Green
    if pct >= 60:
        return "#f39c12"   # Orange
    return "#e74c3c"       # Red


def truncate_text(text: str, max_chars: int = 500) -> str:
    """
    Truncate a text string to a maximum character count with ellipsis.

    Parameters
    ----------
    text : str
        Input text.
    max_chars : int
        Maximum allowed character length.

    Returns
    -------
    str
        Truncated string.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "…"


def sanitise_filename(name: str) -> str:
    """
    Remove characters unsafe for filenames.

    Parameters
    ----------
    name : str
        Raw filename candidate.

    Returns
    -------
    str
        Sanitised filename.
    """
    return re.sub(r"[^\w\-_. ]", "_", name).strip()
