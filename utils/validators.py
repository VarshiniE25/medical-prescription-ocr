"""
utils/validators.py
====================
Validation layer for prescription output dictionaries.
Provides schema validation, field-level checks, and data quality scoring.
"""

import logging
import re
from typing import Dict, Any, List, Tuple

logger = logging.getLogger(__name__)


def validate_prescription_output(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate a formatted prescription output dictionary.

    Checks performed:
    - Required top-level keys present
    - customer_information sub-keys present
    - prescriptions is a list of dicts
    - confidence_score format
    - Basic content quality warnings

    Parameters
    ----------
    data : dict
        Formatted prescription dictionary.

    Returns
    -------
    Tuple[bool, List[str]]
        (is_valid, list_of_error_or_warning_messages)
        is_valid is True if no critical errors found (warnings still ok).
    """
    errors: List[str] = []
    warnings: List[str] = []

    # ── Required keys ────────────────────────────────────────────────────────
    required_keys = {
        "customer_information",
        "symptoms",
        "prescriptions",
        "next_steps",
        "confidence_score",
    }
    missing = required_keys - set(data.keys())
    if missing:
        errors.append(f"Missing required keys: {', '.join(sorted(missing))}")

    # ── customer_information ─────────────────────────────────────────────────
    customer = data.get("customer_information", {})
    if not isinstance(customer, dict):
        errors.append("customer_information must be a dictionary.")
    else:
        for field in ("name", "age", "gender"):
            if field not in customer:
                warnings.append(f"customer_information.{field} is missing.")

        if customer.get("age"):
            _validate_age(customer["age"], warnings)

    # ── symptoms ─────────────────────────────────────────────────────────────
    symptoms = data.get("symptoms", [])
    if not isinstance(symptoms, list):
        errors.append("symptoms must be a list.")
    elif not symptoms:
        warnings.append("No symptoms were extracted.")

    # ── prescriptions ────────────────────────────────────────────────────────
    prescriptions = data.get("prescriptions", [])
    if not isinstance(prescriptions, list):
        errors.append("prescriptions must be a list.")
    elif not prescriptions:
        warnings.append("No prescription medications were extracted.")
    else:
        for i, rx in enumerate(prescriptions):
            if not isinstance(rx, dict):
                errors.append(f"prescriptions[{i}] must be a dictionary.")
                continue
            if not rx.get("medicine"):
                warnings.append(f"prescriptions[{i}] has no medicine name.")
            if not rx.get("dosage"):
                warnings.append(f"prescriptions[{i}] ({rx.get('medicine', '?')}) has no dosage.")
            if not rx.get("frequency"):
                warnings.append(f"prescriptions[{i}] ({rx.get('medicine', '?')}) has no frequency.")

    # ── next_steps ───────────────────────────────────────────────────────────
    next_steps = data.get("next_steps", [])
    if not isinstance(next_steps, list):
        errors.append("next_steps must be a list.")

    # ── confidence_score ─────────────────────────────────────────────────────
    confidence = data.get("confidence_score", "")
    if not _validate_confidence_format(confidence):
        warnings.append(f"confidence_score '{confidence}' has unexpected format.")

    all_messages = errors + warnings
    is_valid = len(errors) == 0

    if is_valid:
        logger.info(f"Validation passed with {len(warnings)} warning(s).")
    else:
        logger.warning(f"Validation failed: {errors}")

    return is_valid, all_messages


def _validate_age(age_str: str, warnings: List[str]) -> None:
    """Warn if age looks implausible."""
    # Extract numeric part
    digits = re.findall(r"\d+", age_str)
    if digits:
        age = int(digits[0])
        if age < 0 or age > 130:
            warnings.append(f"Extracted age '{age_str}' seems implausible.")
    else:
        warnings.append(f"Could not parse numeric age from '{age_str}'.")


def _validate_confidence_format(value: str) -> bool:
    """Check confidence is a percentage string or 'N/A'."""
    if value == "N/A":
        return True
    return bool(re.match(r"^\d{1,3}%$", str(value)))
