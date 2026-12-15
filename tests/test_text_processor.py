"""Unit tests for OCR text post-processing and chapter detection."""

from __future__ import annotations

from pdf_to_epub.text_processor import (
    clean_ocr_page_output,
    clean_page_text,
    strip_repeated_headers_footers,
    structure_into_chapters,
)


def test_clean_page_text_repairs_hyphenation_and_strips_page_numbers() -> None:
    raw = "12\n\nThis is a hy-\nphenated sentence split\nacross lines.\n\nPage 12"
    cleaned = clean_page_text(raw)
    assert cleaned == "This is a hyphenated sentence split across lines."


def test_structure_into_chapters_detects_explicit_headings() -> None:
    pages = [
        "Chapter 1: The Beginning\n\nFirst paragraph of chapter one.",
        "Second paragraph of chapter one.\n\nChapter 2: The Journey\n\nOpening of chapter two.",
    ]
    chapters = structure_into_chapters(pages, clean_text=True, fallback_title="My Book")
    assert len(chapters) == 2
    assert chapters[0].title == "Chapter 1: The Beginning"
    assert chapters[0].paragraphs == [
        "First paragraph of chapter one.",
        "Second paragraph of chapter one.",
    ]
    assert chapters[1].title == "Chapter 2: The Journey"
    assert chapters[1].paragraphs == ["Opening of chapter two."]


def test_structure_into_chapters_falls_back_to_single_chapter_for_short_docs() -> None:
    pages = ["Paragraph one.", "Paragraph two."]
    chapters = structure_into_chapters(pages, fallback_title="Short Guide")
    assert len(chapters) == 1
    assert chapters[0].title == "Short Guide"
    assert chapters[0].paragraphs == ["Paragraph one.", "Paragraph two."]


def test_clean_page_text_handles_bengali_numerals_hyphenation_and_dari() -> None:
    raw = "পৃষ্ঠা ১২\n\nবাংলা-\nদেশের প্রকৃতি\nঅত্যন্ত সুন্দর ।\n\n— ১২ —"
    cleaned = clean_page_text(raw)
    assert cleaned == "বাংলাদেশের প্রকৃতি অত্যন্ত সুন্দর।"


def test_structure_into_chapters_detects_bengali_headings() -> None:
    pages = [
        "ভূমিকা\n\nএই বইটির সূচনা এখানে।",
        "প্রথম অধ্যায়: শৈশব\n\nগ্রামের পথ ধরে হাঁটা।\n\nঅধ্যায় ২: নতুন দিন\n\nসকালের আলো ফুটল।",
    ]
    chapters = structure_into_chapters(pages, fallback_title="বাংলা বই")
    assert len(chapters) == 3
    assert chapters[0].title == "ভূমিকা"
    assert chapters[1].title == "প্রথম অধ্যায়: শৈশব"
    assert chapters[2].title == "অধ্যায় ২: নতুন দিন"


def test_clean_ocr_page_output_removes_garbage_lines_and_inline_symbols() -> None:
    raw = "| ~ = _\n\nবাংলা | বইয়ের া সুন্দর পাতা।।।\n\n. , - | a . ,\n\nদ্বিতীয় অনুচ্ছেদ।"
    cleaned = clean_ocr_page_output(raw, bengali_only=True)
    assert cleaned == "বাংলা বইয়ের সুন্দর পাতা।\n\nদ্বিতীয় অনুচ্ছেদ।"


def test_strip_repeated_headers_footers_removes_running_book_title() -> None:
    pages = [
        "পথের পাঁচালী — ১২\nপ্রথম পাতার মূল লেখা।",
        "পথের পাঁচালী — ১৩\nদ্বিতীয় পাতার মূল লেখা।",
        "পথের পাঁচালী — ১৪\nতৃতীয় পাতার মূল লেখা।",
        "পথের পাঁচালী — ১৫\nচতুর্থ পাতার মূল লেখা।",
    ]
    stripped = strip_repeated_headers_footers(pages)
    assert stripped == [
        "প্রথম পাতার মূল লেখা।",
        "দ্বিতীয় পাতার মূল লেখা।",
        "তৃতীয় পাতার মূল লেখা।",
        "চতুর্থ পাতার মূল লেখা।",
    ]
