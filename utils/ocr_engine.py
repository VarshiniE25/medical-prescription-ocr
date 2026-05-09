
"""
utils/ocr_engine.py
====================
EasyOCR-based text extraction engine for medical prescriptions.
Provides robust text extraction with confidence filtering and
clean text assembly for downstream LLM processing.
"""

import logging
import re
from typing import List, Tuple, Dict, Any

import numpy as np
import easyocr

logger = logging.getLogger(__name__)

# Cache EasyOCR readers
_reader_cache: Dict[str, easyocr.Reader] = {}


def _get_reader(languages: List[str] = None) -> easyocr.Reader:
    """
    Return cached EasyOCR reader instance.
    """
    if languages is None:
        languages = ["en"]

    key = "_".join(sorted(languages))

    if key not in _reader_cache:
        logger.info(f"Initialising EasyOCR reader for languages: {languages}")

        _reader_cache[key] = easyocr.Reader(
            languages,
            gpu=False,
            verbose=False,
        )

        logger.info("EasyOCR reader ready.")

    return _reader_cache[key]


def extract_text(
    image: np.ndarray,
    languages: List[str] = None,
    confidence_threshold: float = 0.15,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Extract text from image using EasyOCR.

    Parameters
    ----------
    image : np.ndarray
        Input preprocessed image
    languages : List[str]
        OCR languages
    confidence_threshold : float
        Minimum confidence score

    Returns
    -------
    Tuple[str, List[Dict]]
        Full extracted text + structured OCR metadata
    """

    if languages is None:
        languages = ["en"]

    logger.info(
        f"Starting OCR extraction (threshold={confidence_threshold})."
    )

    reader = _get_reader(languages)

    # SIMPLE OCR CALL (important for stability)
    raw_results = reader.readtext(
        image,
        detail=1,
        paragraph=False
    )

    logger.info(
        f"EasyOCR returned {len(raw_results)} segments."
    )

    # DEBUG RAW RESULTS
    for r in raw_results:
        logger.info(f"OCR RAW RESULT: {r}")

    # FILTER RESULTS
    filtered_results = []

    for result in raw_results:

        try:
            bbox, text, confidence = result

            logger.info(
                f"Detected Text: {text} | Confidence: {confidence}"
            )

            if confidence >= confidence_threshold:

                cleaned_text = text.strip()

                if cleaned_text:
                    filtered_results.append(
                        (bbox, cleaned_text, confidence)
                    )

        except Exception as e:
            logger.error(f"OCR parsing error: {e}")

    logger.info(
        f"Filtered OCR segments: {len(filtered_results)}"
    )

    # SORT RESULTS
    sorted_results = _sort_reading_order(filtered_results)

    # STRUCTURED OUTPUT
    structured_output = []

    for bbox, text, confidence in sorted_results:

        structured_output.append({
            "text": text,
            "confidence": round(confidence, 4),
            "bbox": bbox,
        })

    # BUILD FINAL TEXT
    full_text = _assemble_text(sorted_results)

    # SAFE POST PROCESSING
    full_text = _post_process_text(full_text)

    logger.info(
        f"Final OCR text length: {len(full_text)} characters."
    )

    logger.info(f"FINAL OCR TEXT:\n{full_text}")

    return full_text, structured_output


# =========================================================
# INTERNAL HELPERS
# =========================================================

def _sort_reading_order(
    results: List[Tuple]
) -> List[Tuple]:
    """
    Sort OCR results in natural reading order.
    """

    def sort_key(item):

        bbox = item[0]

        top_y = min(pt[1] for pt in bbox)
        left_x = min(pt[0] for pt in bbox)

        return (top_y, left_x)

    return sorted(results, key=sort_key)


def _assemble_text(results: List[Tuple]) -> str:
    """
    Convert OCR tuples into readable text.
    """

    if not results:
        return ""

    lines = []

    current_y = None
    current_line = []

    for bbox, text, confidence in results:

        top_y = min(pt[1] for pt in bbox)

        # New line threshold
        if current_y is None:

            current_y = top_y
            current_line.append(text)

        elif abs(top_y - current_y) <= 20:

            current_line.append(text)

        else:

            lines.append(" ".join(current_line))

            current_line = [text]
            current_y = top_y

    # Append last line
    if current_line:
        lines.append(" ".join(current_line))

    return "\n".join(lines)


def _post_process_text(text: str) -> str:
    """
    Minimal safe text cleanup.
    """

    if not text:
        return ""

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Normalize spaces
    text = re.sub(r"[ \t]{2,}", " ", text)

    # Clean line-by-line
    cleaned_lines = []

    for line in text.split("\n"):

        line = line.strip()

        if line:
            cleaned_lines.append(line)

    cleaned_text = "\n".join(cleaned_lines)

    return cleaned_text.strip()