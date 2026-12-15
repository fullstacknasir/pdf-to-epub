"""Unit tests for Tesseract OCR line-context confidence and Bengali garbage filtering."""

from __future__ import annotations

from pdf_to_epub.config import ConversionOptions
from pdf_to_epub.ocr_engine import _reconstruct_text_and_confidence, get_tesseract_status


def test_reconstruct_preserves_low_conf_bengali_words_in_valid_line_while_removing_garbage() -> None:
    tsv_data = {
        # Line 1: real Bengali sentence containing 1-char 'ও' and low-conf conjunct word 'ক্ষুদ্র' plus noise symbols
        # Line 2: standalone low-confidence garbage margin block -> should be dropped entirely
        "block_num": [1, 1, 1, 1, 1, 1, 1, 1, 2, 2],
        "par_num": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "line_num": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "text": ["|", "বাংলা", "ও", "l", "া", "ক্ষুদ্র", "বই।", "~~", "ট্", "ঙ"],
        "conf": [85.0, 92.0, 30.0, 70.0, 88.0, 15.0, 94.0, 90.0, 10.0, 12.0],
    }
    options = ConversionOptions(language="ben", filter_garbage=True, min_confidence=25.0)
    text, avg_conf = _reconstruct_text_and_confidence(tsv_data, options)
    assert text == "বাংলা ও ক্ষুদ্র বই।"
    assert avg_conf is not None and avg_conf > 50.0


def test_reconstruct_preserves_english_words_when_ben_plus_eng_selected() -> None:
    tsv_data = {
        "block_num": [1, 1, 1],
        "par_num": [1, 1, 1],
        "line_num": [1, 1, 1],
        "text": ["বাংলা", "Python", "বই।"],
        "conf": [91.0, 89.0, 93.0],
    }
    options = ConversionOptions(language="ben+eng", filter_garbage=True, min_confidence=25.0)
    text, _ = _reconstruct_text_and_confidence(tsv_data, options)
    assert text == "বাংলা Python বই।"


def test_tesseract_status_excludes_script_prefixes() -> None:
    status = get_tesseract_status()
    assert all(not str(lang).startswith("script/") for lang in status["languages"])
