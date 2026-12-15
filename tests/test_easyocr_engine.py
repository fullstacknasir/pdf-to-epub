"""Unit tests for EasyOCR language mapping and reading-order text reconstruction."""

from __future__ import annotations

import pytest

from pdf_to_epub.config import ConversionOptions
from pdf_to_epub.easyocr_engine import (
    get_easyocr_status,
    map_languages_to_easyocr,
    reconstruct_easyocr_text,
)


def _box(x: float, y: float, w: float, h: float) -> list[list[float]]:
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def test_map_languages_to_easyocr_supports_bengali_and_mixed_codes() -> None:
    assert map_languages_to_easyocr("ben") == ["bn"]
    assert map_languages_to_easyocr("ben+eng") == ["bn", "en"]
    assert map_languages_to_easyocr("eng") == ["en"]
    with pytest.raises(RuntimeError):
        map_languages_to_easyocr("unknown_xyz")


def test_reconstruct_easyocr_text_orders_lines_paragraphs_and_filters_noise() -> None:
    # Out-of-order boxes on line 1 (y=100), line 2 (y=130), and a second paragraph (y=200)
    raw_detections = [
        (_box(180, 102, 80, 22), "বই।", 0.94),
        (_box(40, 100, 70, 22), "বাংলা", 0.91),
        (_box(120, 101, 25, 22), "ও", 0.32),
        (_box(10, 100, 8, 22), "|", 0.85),
        (_box(40, 130, 160, 22), "দ্বিতীয় লাইন।", 0.89),
        # Large vertical gap -> new paragraph
        (_box(40, 200, 180, 22), "নতুন অনুচ্ছেদ।", 0.96),
        # Standalone low-confidence garbage margin box -> dropped
        (_box(40, 280, 30, 20), "ট্", 0.10),
    ]
    options = ConversionOptions(
        ocr_engine="easyocr",
        language="ben",
        filter_garbage=True,
        min_confidence=25.0,
    )
    text, avg_conf = reconstruct_easyocr_text(raw_detections, options)
    assert text == "বাংলা ও বই।\nদ্বিতীয় লাইন।\n\nনতুন অনুচ্ছেদ।"
    assert avg_conf is not None and avg_conf > 70.0


def test_easyocr_status_reports_available_when_installed() -> None:
    status = get_easyocr_status()
    assert status["available"] is True
    assert status["has_bengali"] is True
