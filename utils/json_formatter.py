"""
utils/json_formatter.py
========================
Normalise and enrich the raw LLM-parsed prescription dictionary
to ensure schema compliance and clean values before display/storage.
"""

import logging
import re
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# Expected schema shape
REQUIRED_KEYS = {
    "customer_information",
    "symptoms",
    "prescriptions",
    "next_steps",
    "confidence_score",
}

CUSTOMER_FIELDS = {"name", "age", "gender"}


def format_output(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and normalise the LLM output dictionary.

    - Ensures all required keys are present.
    - Coerces list fields to lists.
    - Strips whitespace from all string values.
    - Normalises confidence_score to percentage string.
    - Cleans prescription entries.

    Parameters
    ----------
    raw : dict
        Raw dictionary from llm_parser.parse_with_llm.

    Returns
    -------
    dict
        Cleaned, schema-compliant prescription dictionary.
    """
    logger.info("Formatting LLM output.")

    output = {}

    # ── customer_information ─────────────────────────────────────────────────
    customer_raw = raw.get("customer_information", {})
    if not isinstance(customer_raw, dict):
        customer_raw = {}
    output["customer_information"] = {
        "name": _clean_str(customer_raw.get("name", "")),
        "age": _clean_str(customer_raw.get("age", "")),
        "gender": _normalise_gender(customer_raw.get("gender", "")),
    }

    # ── symptoms ─────────────────────────────────────────────────────────────
    output["symptoms"] = _to_str_list(raw.get("symptoms", []))

    # ── prescriptions ────────────────────────────────────────────────────────
    raw_prescriptions = raw.get("prescriptions", [])
    output["prescriptions"] = _format_prescriptions(raw_prescriptions)

    # ── next_steps ───────────────────────────────────────────────────────────
    output["next_steps"] = _to_str_list(raw.get("next_steps", []))

    # ── confidence_score ─────────────────────────────────────────────────────
    output["confidence_score"] = _normalise_confidence(raw.get("confidence_score", "0%"))

    logger.info("JSON formatting complete.")
    return output


# ─── Internal helpers ────────────────────────────────────────────────────────

def _clean_str(value: Any) -> str:
    """Convert any value to a stripped string."""
    if value is None:
        return ""
    return str(value).strip()


def _to_str_list(value: Any) -> List[str]:
    """
    Ensure a value is a list of non-empty strings.
    Handles: list, comma-separated string, single string.
    """
    if isinstance(value, list):
        return [_clean_str(v) for v in value if _clean_str(v)]
    if isinstance(value, str):
        if not value.strip():
            return []
        # Try splitting on common delimiters
        parts = re.split(r"[;,\n]", value)
        return [p.strip() for p in parts if p.strip()]
    return []


def _format_prescriptions(raw: Any) -> List[Dict[str, str]]:
    """
    Normalise prescription list entries.
    Each entry must have: medicine, dosage, frequency.
    """
    if not isinstance(raw, list):
        return []

    cleaned = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        med = _clean_str(item.get("medicine", ""))
        if not med:
            continue  # Skip entries with no medicine name
        cleaned.append({
            "medicine": med,
            "dosage": _clean_str(item.get("dosage", "")),
            "frequency": _clean_str(item.get("frequency", "")),
        })

    logger.debug(f"Formatted {len(cleaned)} prescription entries.")
    return cleaned


def _normalise_gender(value: Any) -> str:
    """Normalise gender string to Male / Female / Other / ''."""
    v = _clean_str(value).lower()
    if v in {"m", "male"}:
        return "Male"
    if v in {"f", "female"}:
        return "Female"
    if v in {"o", "other", "non-binary", "nonbinary"}:
        return "Other"
    if v:
        return value.strip().title()
    return ""


def _normalise_confidence(value: Any) -> str:
    """
    Ensure confidence score is a percentage string like '85%'.
    Accepts: '85%', '0.85', '85', 85 (int/float).
    """
    raw = _clean_str(value)
    if raw.endswith("%"):
        try:
            pct = float(raw[:-1])
            return f"{min(100, max(0, pct)):.0f}%"
        except ValueError:
            pass

    try:
        num = float(raw)
        if 0 <= num <= 1:
            return f"{num * 100:.0f}%"
        if 1 < num <= 100:
            return f"{num:.0f}%"
    except ValueError:
        pass

    return "N/A"
