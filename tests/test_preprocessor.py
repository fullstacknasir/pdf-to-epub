"""Unit tests for OpenCV image preprocessing utilities."""

from __future__ import annotations

import cv2
import numpy as np

from pdf_to_epub.config import ConversionOptions
from pdf_to_epub.preprocessor import (
    apply_threshold,
    crop_vertical_margins,
    deskew_image,
    estimate_skew_angle,
    preprocess_for_ocr,
    remove_dark_borders_and_lines,
    remove_small_speckles,
)


def _make_sample_text_page(angle: float = 0.0) -> np.ndarray:
    """Create a synthetic white page with dark text lines, optionally rotated."""
    image = np.full((600, 800, 3), 255, dtype=np.uint8)
    for row in range(120, 500, 50):
        cv2.putText(
            image,
            "Sample line of book text for OpenCV testing",
            (60, row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    if angle != 0.0:
        center = (400.0, 300.0)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        image = cv2.warpAffine(
            image,
            matrix,
            (800, 600),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
    return image


def test_preprocess_outputs_binary_image_for_otsu_and_adaptive() -> None:
    page = _make_sample_text_page()
    for method in ("otsu", "adaptive"):
        options = ConversionOptions(threshold_method=method, denoise=True, deskew=True)
        processed = preprocess_for_ocr(page, options)
        assert processed.ndim == 2
        assert processed.shape == page.shape[:2]
        unique_values = set(np.unique(processed).tolist())
        assert unique_values.issubset({0, 255})


def test_crop_vertical_margins_reduces_height() -> None:
    page = np.full((400, 300, 3), 255, dtype=np.uint8)
    cropped = crop_vertical_margins(page, top_percent=10.0, bottom_percent=10.0)
    assert cropped.shape == (320, 300, 3)


def test_deskew_reduces_detected_skew_angle() -> None:
    for skew in (-4.5, 4.5):
        tilted_bgr = _make_sample_text_page(angle=skew)
        tilted_gray = cv2.cvtColor(tilted_bgr, cv2.COLOR_BGR2GRAY)
        before = abs(estimate_skew_angle(tilted_gray))
        corrected = deskew_image(tilted_gray)
        after = abs(estimate_skew_angle(corrected))
        assert before > 1.0
        assert after < 1.0


def test_apply_threshold_none_preserves_grayscale() -> None:
    gray = np.linspace(0, 255, 256, dtype=np.uint8).reshape(16, 16)
    result = apply_threshold(gray, "none")
    assert np.array_equal(result, gray)


def test_remove_dark_borders_and_lines_clears_edge_bands_and_keeps_center_text() -> None:
    for fill_val, ink_val in ((255, 0), (240, 35)):
        page = np.full((400, 300), fill_val, dtype=np.uint8)
        # Dark left scan border touching edge
        page[:, :12] = ink_val
        # Long horizontal divider line
        page[50:53, 30:270] = ink_val
        # Center text block that must remain intact
        page[180:200, 120:160] = ink_val

        cleaned = remove_dark_borders_and_lines(page)
        assert np.all(cleaned[:, :12] == 255)
        assert np.all(cleaned[50:53, 30:270] == 255)
        assert np.any(cleaned[180:200, 120:160] == ink_val)


def test_remove_small_speckles_erases_dust_but_keeps_larger_dots() -> None:
    binary = np.full((100, 100), 255, dtype=np.uint8)
    # 2px dust speckle -> should be removed
    binary[10:11, 10:12] = 0
    # 25px nukta/dot -> should be preserved
    binary[50:55, 50:55] = 0

    cleaned = remove_small_speckles(binary)
    assert np.all(cleaned[10:11, 10:12] == 255)
    assert np.all(cleaned[50:55, 50:55] == 0)
