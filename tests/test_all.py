"""
tests/test_all.py
==================
Unit tests for MedScript AI utilities.
Run with: python -m pytest tests/ -v
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.json_formatter import format_output, _normalise_confidence, _to_str_list
from utils.validators import validate_prescription_output
from utils.helpers import (
    format_processing_time,
    get_confidence_color,
    generate_download_json,
    sanitise_filename,
    truncate_text,
)
from utils.ocr_engine import (
    _filter_by_confidence,
    _post_process_text,
    _assemble_text,
)


# ─── json_formatter tests ─────────────────────────────────────────────────────

class TestFormatOutput:
    def _base_input(self):
        return {
            "customer_information": {"name": "John Smith", "age": "45", "gender": "M"},
            "symptoms": ["Hypertension", "Headache"],
            "prescriptions": [
                {"medicine": "Amlodipine", "dosage": "5mg", "frequency": "Once daily"}
            ],
            "next_steps": ["Follow-up in 2 weeks"],
            "confidence_score": "85%",
        }

    def test_basic_output(self):
        result = format_output(self._base_input())
        assert result["customer_information"]["name"] == "John Smith"
        assert result["customer_information"]["gender"] == "Male"
        assert len(result["prescriptions"]) == 1
        assert result["confidence_score"] == "85%"

    def test_missing_keys_filled(self):
        result = format_output({})
        assert "customer_information" in result
        assert "symptoms" in result
        assert "prescriptions" in result
        assert "next_steps" in result
        assert "confidence_score" in result

    def test_empty_medicine_skipped(self):
        data = self._base_input()
        data["prescriptions"].append({"medicine": "", "dosage": "10mg", "frequency": "daily"})
        result = format_output(data)
        assert all(rx["medicine"] for rx in result["prescriptions"])

    def test_symptoms_string_to_list(self):
        data = self._base_input()
        data["symptoms"] = "Fever, Cough, Headache"
        result = format_output(data)
        assert isinstance(result["symptoms"], list)
        assert len(result["symptoms"]) == 3

    def test_gender_normalisation(self):
        for raw, expected in [("M", "Male"), ("f", "Female"), ("Female", "Female"), ("", "")]:
            data = self._base_input()
            data["customer_information"]["gender"] = raw
            result = format_output(data)
            assert result["customer_information"]["gender"] == expected


class TestNormaliseConfidence:
    def test_percentage_string(self):
        assert _normalise_confidence("85%") == "85%"

    def test_decimal(self):
        assert _normalise_confidence("0.85") == "85%"

    def test_plain_number(self):
        assert _normalise_confidence("75") == "75%"

    def test_invalid(self):
        assert _normalise_confidence("high") == "N/A"

    def test_over_100_clamped(self):
        assert _normalise_confidence("150%") == "100%"


class TestToStrList:
    def test_list_input(self):
        assert _to_str_list(["a", "b", "c"]) == ["a", "b", "c"]

    def test_comma_string(self):
        result = _to_str_list("Fever, Cough, Fatigue")
        assert len(result) == 3

    def test_empty_string(self):
        assert _to_str_list("") == []

    def test_none_input(self):
        assert _to_str_list(None) == []

    def test_filters_empty_items(self):
        assert _to_str_list(["a", "", "b", " "]) == ["a", "b"]


# ─── validators tests ─────────────────────────────────────────────────────────

class TestValidators:
    def _valid_data(self):
        return {
            "customer_information": {"name": "Jane", "age": "30", "gender": "Female"},
            "symptoms": ["Cough"],
            "prescriptions": [
                {"medicine": "Paracetamol", "dosage": "500mg", "frequency": "Three times daily"}
            ],
            "next_steps": ["Rest", "Hydrate"],
            "confidence_score": "90%",
        }

    def test_valid_passes(self):
        is_valid, errors = validate_prescription_output(self._valid_data())
        assert is_valid is True

    def test_missing_key_fails(self):
        data = self._valid_data()
        del data["prescriptions"]
        is_valid, errors = validate_prescription_output(data)
        assert is_valid is False
        assert any("prescriptions" in e for e in errors)

    def test_empty_prescriptions_warns(self):
        data = self._valid_data()
        data["prescriptions"] = []
        is_valid, messages = validate_prescription_output(data)
        assert is_valid is True  # Warning, not error
        assert any("medications" in m.lower() for m in messages)

    def test_bad_age_warns(self):
        data = self._valid_data()
        data["customer_information"]["age"] = "200"
        is_valid, messages = validate_prescription_output(data)
        assert is_valid is True
        assert any("age" in m.lower() or "implaus" in m.lower() for m in messages)

    def test_customer_info_not_dict_fails(self):
        data = self._valid_data()
        data["customer_information"] = "John Smith"
        is_valid, errors = validate_prescription_output(data)
        assert is_valid is False


# ─── helpers tests ────────────────────────────────────────────────────────────

class TestHelpers:
    def test_format_time_seconds(self):
        assert format_processing_time(4.2) == "4.2s"

    def test_format_time_minutes(self):
        result = format_processing_time(65.3)
        assert "1m" in result

    def test_confidence_green(self):
        assert get_confidence_color("90%") == "#2ecc71"

    def test_confidence_orange(self):
        assert get_confidence_color("70%") == "#f39c12"

    def test_confidence_red(self):
        assert get_confidence_color("40%") == "#e74c3c"

    def test_confidence_invalid(self):
        assert get_confidence_color("N/A") == "#808080"

    def test_download_json_bytes(self):
        data = {"key": "value"}
        result = generate_download_json(data)
        assert isinstance(result, bytes)
        parsed = json.loads(result)
        assert parsed["key"] == "value"

    def test_sanitise_filename(self):
        result = sanitise_filename("hello/world:test*file?.json")
        assert "/" not in result
        assert ":" not in result

    def test_truncate_text_short(self):
        text = "short text"
        assert truncate_text(text, 100) == text

    def test_truncate_text_long(self):
        text = "a " * 300
        result = truncate_text(text, 50)
        assert len(result) <= 55  # Allow for ellipsis


# ─── ocr_engine internal tests ───────────────────────────────────────────────

class TestOCRInternals:
    def _make_fake_results(self):
        """Create fake EasyOCR-style result tuples."""
        return [
            ([[0, 0], [100, 0], [100, 20], [0, 20]], "Patient Name: John", 0.95),
            ([[0, 30], [100, 30], [100, 50], [0, 50]], "Age: 45", 0.88),
            ([[0, 60], [100, 60], [100, 80], [0, 80]], "Very Low Conf", 0.1),
        ]

    def test_filter_confidence(self):
        results = self._make_fake_results()
        filtered = _filter_by_confidence(results, threshold=0.5)
        assert len(filtered) == 2
        assert all(r[2] >= 0.5 for r in filtered)

    def test_assemble_text_basic(self):
        results = [
            ([[0, 0], [100, 0], [100, 20], [0, 20]], "Hello", 0.9),
            ([[0, 30], [100, 30], [100, 50], [0, 50]], "World", 0.9),
        ]
        text = _assemble_text(results)
        assert "Hello" in text
        assert "World" in text

    def test_post_process_removes_blanks(self):
        text = "Line 1\n\n\n\n\nLine 2"
        result = _post_process_text(text)
        assert "\n\n\n" not in result

    def test_post_process_strips_lines(self):
        text = "  Padded  \n  More padding  "
        result = _post_process_text(text)
        for line in result.split("\n"):
            assert line == line.strip()


# ─── Runner ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
