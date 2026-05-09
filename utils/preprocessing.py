"""
utils/preprocessing.py
=======================
Image preprocessing pipeline for medical prescription OCR.
Applies a series of OpenCV and Pillow transformations to maximise
OCR accuracy on printed, scanned, and noisy prescription images.
"""

import logging
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import io

logger = logging.getLogger(__name__)


def preprocess_image(
    image_bytes: bytes,
    enhance_contrast: bool = True,
    denoise: bool = True,
    sharpen: bool = True,
    target_dpi: int = 300,
) -> Tuple[np.ndarray, Image.Image]:
    """
    Full preprocessing pipeline for a prescription image.

    Steps
    -----
    1. Decode bytes → PIL Image
    2. Resize / upscale to target DPI equivalent
    3. Convert to grayscale
    4. Denoise (Non-local Means)
    5. Adaptive thresholding
    6. Deskew (rotate correction)
    7. Contrast enhancement
    8. Sharpening

    Parameters
    ----------
    image_bytes : bytes
        Raw image file bytes.
    enhance_contrast : bool
        Apply CLAHE contrast enhancement.
    denoise : bool
        Apply Non-local Means denoising.
    sharpen : bool
        Apply unsharp-mask sharpening.
    target_dpi : int
        Target DPI for upscaling small images.

    Returns
    -------
    Tuple[np.ndarray, PIL.Image.Image]
        (preprocessed OpenCV array for OCR, PIL image for display)
    """
    logger.info("Starting image preprocessing pipeline.")

    # ── Step 1: Decode ───────────────────────────────────────────────────────
    pil_image = _decode_image(image_bytes)
    logger.debug(f"Original size: {pil_image.size}")

    # ── Step 2: Resize ───────────────────────────────────────────────────────
    pil_image = _resize_for_ocr(pil_image, min_height=1200)

    # ── Step 3: Convert to OpenCV ────────────────────────────────────────────
    cv_img = _pil_to_cv2(pil_image)

    # ── Step 4: Grayscale ────────────────────────────────────────────────────
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    logger.debug("Converted to grayscale.")

    # ── Step 5: Denoise ──────────────────────────────────────────────────────
    if denoise:
        gray = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
        logger.debug("Applied denoising.")

    # ── Step 6: Deskew ───────────────────────────────────────────────────────
    gray = _deskew(gray)
    logger.debug("Applied deskew.")

    # ── Step 7: Adaptive Threshold ───────────────────────────────────────────
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=15,
        C=10,
    )
    logger.debug("Applied adaptive thresholding.")

    # ── Step 8: Contrast (CLAHE) ─────────────────────────────────────────────
    if enhance_contrast:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        # Blend threshold with enhanced
        processed = cv2.addWeighted(binary, 0.5, enhanced, 0.5, 0)
    else:
        processed = binary

    # ── Step 9: Sharpen ──────────────────────────────────────────────────────
    if sharpen:
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        processed = cv2.filter2D(processed, -1, kernel)
        logger.debug("Applied sharpening kernel.")

    # ── Step 10: Morphological cleanup ──────────────────────────────────────
    kernel_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel_morph)

    # ── Build display PIL image ──────────────────────────────────────────────
    display_pil = Image.fromarray(processed)

    logger.info("Image preprocessing pipeline complete.")
    return processed, display_pil


# ─── Internal helpers ────────────────────────────────────────────────────────

def _decode_image(image_bytes: bytes) -> Image.Image:
    """Decode raw bytes to a PIL Image, handling various formats."""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img = img.convert("RGB")
        return img
    except Exception as exc:
        logger.error(f"Failed to decode image: {exc}")
        raise ValueError(f"Cannot decode image bytes: {exc}") from exc


def _resize_for_ocr(image: Image.Image, min_height: int = 1200) -> Image.Image:
    """Upscale image if it is too small for reliable OCR."""
    w, h = image.size
    if h < min_height:
        scale = min_height / h
        new_w = int(w * scale)
        image = image.resize((new_w, min_height), Image.LANCZOS)
        logger.debug(f"Upscaled image to {new_w}×{min_height}.")
    return image


def _pil_to_cv2(pil_image: Image.Image) -> np.ndarray:
    """Convert PIL Image to OpenCV BGR ndarray."""
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def _cv2_to_pil(cv_img: np.ndarray) -> Image.Image:
    """Convert OpenCV BGR ndarray to PIL Image."""
    if len(cv_img.shape) == 2:
        return Image.fromarray(cv_img)
    return Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))


def _deskew(gray: np.ndarray) -> np.ndarray:
    """
    Detect and correct image skew using Hough line transform.
    Handles tilt up to ±15 degrees.
    """
    try:
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=200)
        if lines is None:
            return gray

        angles = []
        for line in lines[:20]:  # Use top 20 lines only
            rho, theta = line[0]
            angle = np.degrees(theta) - 90
            if -15 < angle < 15:
                angles.append(angle)

        if not angles:
            return gray

        median_angle = np.median(angles)
        if abs(median_angle) < 0.5:
            return gray  # Skip tiny corrections

        h, w = gray.shape
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        deskewed = cv2.warpAffine(
            gray, rotation_matrix, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        logger.debug(f"Deskewed image by {median_angle:.2f}°.")
        return deskewed
    except Exception as e:
        logger.warning(f"Deskew failed (non-critical): {e}")
        return gray
