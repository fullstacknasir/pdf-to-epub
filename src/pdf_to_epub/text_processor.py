"""Text post-processing, garbage-line filtering, paragraph reconstruction, and chapter detection."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Set

PAGES_PER_FALLBACK_SECTION = 10
MAX_HEADING_LENGTH = 90
MIN_PAGES_FOR_REPEATED_HEADER = 4
REPEATED_HEADER_MIN_RATIO = 0.35
MAX_RUNNING_HEADER_LENGTH = 70

# Supports both ASCII and Bengali characters split across line breaks by a hyphen
HYPHEN_LINEBREAK_PATTERN = re.compile(
    r"([A-Za-z0-9\u0980-\u09FF])-\n([A-Za-z0-9\u0980-\u09FF])"
)

# Matches isolated Arabic (0-9) or Bengali (০-৯) page numbers, optionally prefixed with Page / পৃষ্ঠা
STANDALONE_PAGE_NUMBER_PATTERN = re.compile(
    r"^\s*(?:[-–—]\s*)?(?:(?:page|পৃষ্ঠা|পৃঃ|পৃ\.)\s*)?[0-9\u09E6-\u09EF]{1,5}(?:\s*[-–—])?\s*$",
    re.IGNORECASE,
)

BENGALI_ORDINALS = (
    r"প্রথম|দ্বিতীয়|তৃতীয়|চতুর্থ|পঞ্চম|ষষ্ঠ|সপ্তম|অষ্টম|নবম|দশম|"
    r"একাদশ|দ্বাদশ|ত্রয়োদশ|চতুর্দশ|পঞ্চদশ|ষোড়শ|সপ্তদশ|অষ্টাদশ|উনবিংশ|বিংশ"
)
BENGALI_SECTION_WORDS = r"অধ্যায়|পরিচ্ছেদ|পর্ব|খণ্ড|খন্ড|অংশ|কথা|প্রসঙ্গ"
BENGALI_STANDALONE_HEADINGS = (
    r"ভূমিকা|মুখবন্ধ|প্রস্তাবনা|নিবেদন|উৎসর্গ|উপসংহার|পরিশিষ্ট|সূচিপত্র|প্রাককথন|কৈফিয়ত"
)

CHAPTER_HEADING_PATTERN = re.compile(
    rf"^(?:"
    rf"(?:chapter|part|section|book|prologue|epilogue|introduction|preface|appendix)"
    rf"(?:\s+(?:\d+|[ivxlcdm]+|[a-z]+))?(?:[:.\-–—]\s*.*)?"
    rf"|(?:(?:{BENGALI_ORDINALS})\s+(?:{BENGALI_SECTION_WORDS})(?:[:.\-–—।]?\s*.*)?)"
    rf"|(?:(?:{BENGALI_SECTION_WORDS})(?:\s*[-–—:.]?\s*(?:[0-9\u09E6-\u09EF]+|{BENGALI_ORDINALS}))?(?:[:.\-–—।]?\s*.*)?)"
    rf"|(?:{BENGALI_STANDALONE_HEADINGS})(?:[:.\-–—।]?\s*.*)?"
    rf")$",
    re.IGNORECASE,
)

LIST_ITEM_PATTERN = re.compile(r"^\s*(?:[-•*]|[0-9\u09E6-\u09EF]+[.)।])\s+")
DARI_SPACING_PATTERN = re.compile(r"\s+([।,;?!])")
MEANINGFUL_CHAR_PATTERN = re.compile(r"[A-Za-z0-9\u0980-\u09FF]")
BENGALI_OR_DIGIT_PATTERN = re.compile(r"[\u0980-\u09FF0-9]")
INLINE_NOISE_SYMBOL_PATTERN = re.compile(r"(?:^|\s)[|~`^_=\\<>@#¢£¥§©®°±×÷¬¤•†‡¶¦¨¯´¸]+(?=\s|$)")
REPEATED_DARI_PATTERN = re.compile(r"([।?!]){2,}")
REPEATED_DASH_PATTERN = re.compile(r"[-_=~|]{3,}")
ORPHAN_COMBINING_MARK_PATTERN = re.compile(
    r"(?:^|\s)[\u0981-\u0983\u09BC\u09BE-\u09C4\u09C7-\u09C8\u09CB-\u09CD\u09D7\u09E2-\u09E3]+(?=\s|$)"
)
DIGITS_FOR_HEADER_NORM = re.compile(r"[0-9\u09E6-\u09EF]+")


@dataclass
class Chapter:
    """Structured chapter ready for XHTML rendering inside an EPUB."""

    title: str
    paragraphs: List[str] = field(default_factory=list)


def normalize_bengali_unicode(text: str) -> str:
    """Normalize decomposed Bengali glyphs (e.g., nukta combinations) to canonical NFC form."""
    normalized = unicodedata.normalize("NFC", text)
    # Remove stray zero-width spaces sometimes emitted by OCR while keeping ZWNJ/ZWJ for conjuncts
    normalized = normalized.replace("\u200b", "").replace("\ufeff", "")
    return normalized


def clean_ocr_page_output(raw_text: str, bengali_only: bool = False) -> str:
    """Immediately strip OCR garbage symbols, orphan combining marks, and noise lines from a page."""
    if not raw_text:
        return ""

    normalized = normalize_bengali_unicode(raw_text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_paragraphs: List[str] = []
    for raw_para in re.split(r"\n{2,}", normalized):
        cleaned_lines: List[str] = []
        for raw_line in raw_para.split("\n"):
            line = _clean_single_ocr_line(raw_line, bengali_only=bengali_only)
            if line:
                cleaned_lines.append(line)
        if cleaned_lines:
            cleaned_paragraphs.append("\n".join(cleaned_lines))

    return "\n\n".join(cleaned_paragraphs).strip()


def clean_page_text(raw_text: str) -> str:
    """Repair OCR line-break artifacts, hyphenation, Bengali punctuation, and edge page numbers."""
    if not raw_text:
        return ""

    cleaned_ocr = clean_ocr_page_output(raw_text, bengali_only=False)
    if not cleaned_ocr:
        return ""

    lines = cleaned_ocr.split("\n")
    lines = _strip_edge_page_numbers(lines)
    joined = "\n".join(lines).strip()
    if not joined:
        return ""

    dehyphenated = HYPHEN_LINEBREAK_PATTERN.sub(r"\1\2", joined)
    raw_paragraphs = re.split(r"\n{2,}", dehyphenated)
    cleaned_paragraphs = [
        _normalize_paragraph(paragraph) for paragraph in raw_paragraphs
    ]
    return "\n\n".join(p for p in cleaned_paragraphs if p)


def strip_repeated_headers_footers(page_texts: List[str]) -> List[str]:
    """Remove identical running headers/footers that repeat across many pages of a book."""
    if len(page_texts) < MIN_PAGES_FOR_REPEATED_HEADER:
        return page_texts

    split_pages = [text.split("\n") if text.strip() else [] for text in page_texts]
    non_empty_count = sum(1 for lines in split_pages if lines)
    if non_empty_count < MIN_PAGES_FOR_REPEATED_HEADER:
        return page_texts

    threshold = max(3, int(non_empty_count * REPEATED_HEADER_MIN_RATIO))
    top_counts: Counter = Counter()
    bottom_counts: Counter = Counter()

    for lines in split_pages:
        if not lines:
            continue
        top_key = _normalize_header_key(lines[0])
        if top_key:
            top_counts[top_key] += 1
        if len(lines) > 1:
            bottom_key = _normalize_header_key(lines[-1])
            if bottom_key:
                bottom_counts[bottom_key] += 1

    repeated_tops: Set[str] = {k for k, v in top_counts.items() if v >= threshold}
    repeated_bottoms: Set[str] = {k for k, v in bottom_counts.items() if v >= threshold}
    if not repeated_tops and not repeated_bottoms:
        return page_texts

    cleaned_pages: List[str] = []
    for lines in split_pages:
        updated = list(lines)
        if updated and _normalize_header_key(updated[0]) in repeated_tops:
            updated.pop(0)
        if updated and _normalize_header_key(updated[-1]) in repeated_bottoms:
            updated.pop()
        cleaned_pages.append("\n".join(updated).strip())
    return cleaned_pages


def structure_into_chapters(
    page_texts: List[str],
    clean_text: bool = True,
    fallback_title: str = "Document",
) -> List[Chapter]:
    """Convert ordered per-page texts into structured EPUB chapters."""
    processed_pages = [
        clean_page_text(text) if clean_text else normalize_bengali_unicode(text).strip()
        for text in page_texts
    ]
    if clean_text:
        processed_pages = strip_repeated_headers_footers(processed_pages)

    non_empty_pages = [
        (index + 1, text) for index, text in enumerate(processed_pages) if text
    ]
    if not non_empty_pages:
        return [Chapter(title=fallback_title, paragraphs=["(No text extracted.)"])]

    detected = _split_by_headings(non_empty_pages)
    if len(detected) > 1 or (len(detected) == 1 and detected[0].title != "__preamble__"):
        return _finalize_detected_chapters(detected, fallback_title)

    return _group_by_page_sections(non_empty_pages, fallback_title)


def _clean_single_ocr_line(raw_line: str, bengali_only: bool) -> str:
    """Clean inline OCR noise symbols from a line and drop pure garbage lines."""
    line = raw_line.strip()
    if not line:
        return ""

    line = INLINE_NOISE_SYMBOL_PATTERN.sub(" ", line)
    line = ORPHAN_COMBINING_MARK_PATTERN.sub(" ", line)
    line = REPEATED_DASH_PATTERN.sub(" ", line)
    line = REPEATED_DARI_PATTERN.sub(r"\1", line)
    line = re.sub(r"\s+", " ", line).strip()
    line = DARI_SPACING_PATTERN.sub(r"\1", line)

    if not line or _is_garbage_line(line, bengali_only=bengali_only):
        return ""
    return line


def _is_garbage_line(line: str, bengali_only: bool) -> bool:
    """Return True if a line is predominantly OCR noise rather than readable text."""
    non_space = [ch for ch in line if not ch.isspace()]
    if not non_space:
        return True

    meaningful = [
        ch for ch in non_space
        if (BENGALI_OR_DIGIT_PATTERN if bengali_only else MEANINGFUL_CHAR_PATTERN).match(ch)
    ]
    if not meaningful:
        return True

    # Lines mostly made of punctuation/symbols (e.g. ". , - | a . ,") are scan artifacts
    if len(non_space) >= 4 and (len(meaningful) / len(non_space)) < 0.4:
        return True

    return False


def _normalize_header_key(line: str) -> str:
    """Normalize a candidate header/footer line by ignoring page numbers and extra spaces."""
    stripped = line.strip()
    if not stripped or len(stripped) > MAX_RUNNING_HEADER_LENGTH:
        return ""
    if _is_chapter_heading(stripped):
        return ""
    without_digits = DIGITS_FOR_HEADER_NORM.sub("", stripped)
    return re.sub(r"[\s\-–—|:]+", " ", without_digits).strip().lower()


def _strip_edge_page_numbers(lines: List[str]) -> List[str]:
    """Remove isolated Arabic or Bengali page numbers from the top or bottom of a page."""
    trimmed = list(lines)
    while trimmed and (
        not trimmed[0].strip() or STANDALONE_PAGE_NUMBER_PATTERN.match(trimmed[0])
    ):
        trimmed.pop(0)
    while trimmed and (
        not trimmed[-1].strip() or STANDALONE_PAGE_NUMBER_PATTERN.match(trimmed[-1])
    ):
        trimmed.pop()
    return trimmed


def _normalize_paragraph(paragraph: str) -> str:
    """Merge hard-wrapped lines inside a paragraph while preserving list items."""
    lines = [line.strip() for line in paragraph.split("\n") if line.strip()]
    if not lines:
        return ""
    if any(LIST_ITEM_PATTERN.match(line) for line in lines):
        return "\n".join(DARI_SPACING_PATTERN.sub(r"\1", line) for line in lines)
    merged = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return DARI_SPACING_PATTERN.sub(r"\1", merged)


def _is_chapter_heading(paragraph: str) -> bool:
    """Detect whether a single-line paragraph looks like an English or Bengali chapter heading."""
    if "\n" in paragraph or len(paragraph) > MAX_HEADING_LENGTH:
        return False
    return bool(CHAPTER_HEADING_PATTERN.match(paragraph.strip()))


def _split_by_headings(non_empty_pages: List[tuple[int, str]]) -> List[Chapter]:
    """Split page paragraphs into chapters wherever a chapter heading line appears."""
    chapters: List[Chapter] = []
    current: Optional[Chapter] = None

    for _, page_text in non_empty_pages:
        for paragraph in re.split(r"\n{2,}", page_text):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if _is_chapter_heading(paragraph):
                current = Chapter(title=paragraph, paragraphs=[])
                chapters.append(current)
                continue
            if current is None:
                current = Chapter(title="__preamble__", paragraphs=[])
                chapters.append(current)
            current.paragraphs.append(paragraph)

    return chapters


def _finalize_detected_chapters(
    chapters: List[Chapter], fallback_title: str
) -> List[Chapter]:
    """Rename any leading untitled preamble and ensure every chapter has content."""
    result: List[Chapter] = []
    for chapter in chapters:
        title = fallback_title if chapter.title == "__preamble__" else chapter.title
        paragraphs = chapter.paragraphs or [""]
        result.append(Chapter(title=title, paragraphs=paragraphs))
    return result


def _group_by_page_sections(
    non_empty_pages: List[tuple[int, str]], fallback_title: str
) -> List[Chapter]:
    """Group pages into a single chapter or fixed-size sections when no headings exist."""
    if len(non_empty_pages) <= PAGES_PER_FALLBACK_SECTION:
        paragraphs = [
            para.strip()
            for _, text in non_empty_pages
            for para in re.split(r"\n{2,}", text)
            if para.strip()
        ]
        return [Chapter(title=fallback_title, paragraphs=paragraphs)]

    sections: List[Chapter] = []
    for start in range(0, len(non_empty_pages), PAGES_PER_FALLBACK_SECTION):
        chunk = non_empty_pages[start : start + PAGES_PER_FALLBACK_SECTION]
        first_page = chunk[0][0]
        last_page = chunk[-1][0]
        title = f"Pages {first_page}–{last_page}"
        paragraphs = [
            para.strip()
            for _, text in chunk
            for para in re.split(r"\n{2,}", text)
            if para.strip()
        ]
        sections.append(Chapter(title=title, paragraphs=paragraphs))
    return sections
