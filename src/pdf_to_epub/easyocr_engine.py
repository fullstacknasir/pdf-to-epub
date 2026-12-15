"""EasyOCR backend with lazy cached PyTorch reader and reading-order paragraph reconstruction."""

from __future__ import annotations

import importlib.util
import statistics
import threading
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pdf_to_epub.config import ConversionOptions
from pdf_to_epub.text_processor import clean_ocr_page_output

TESSERACT_TO_EASYOCR_LANG = {
    "ben": "bn",
    "bn": "bn",
    "eng": "en",
    "en": "en",
    "hin": "hi",
    "hi": "hi",
    "ara": "ar",
    "ar": "ar",
    "fra": "fr",
    "fr": "fr",
    "deu": "de",
    "de": "de",
    "spa": "es",
    "es": "es",
    "ita": "it",
    "it": "it",
    "por": "pt",
    "pt": "pt",
    "rus": "ru",
    "ru": "ru",
    "urd": "ur",
    "ur": "ur",
    "asm": "as",
    "as": "as",
    "nep": "ne",
    "ne": "ne",
    "mar": "mr",
    "mr": "mr",
    "tam": "ta",
    "ta": "ta",
    "tel": "te",
    "te": "te",
    "jpn": "ja",
    "ja": "ja",
    "kor": "ko",
    "ko": "ko",
    "chi_sim": "ch_sim",
    "chi_tra": "ch_tra",
}

LINE_GROUP_Y_RATIO = 0.55
PARAGRAPH_GAP_RATIO = 0.75

_reader_lock = threading.Lock()
_inference_lock = threading.Lock()
_reader_cache: Dict[Tuple[str, ...], Any] = {}


@dataclass(frozen=True)
class _DetectedBox:
    """Normalized EasyOCR detection box with coordinates and 0-100 confidence."""

    x_min: float
    y_min: float
    y_max: float
    y_center: float
    height: float
    text: str
    conf: float


def get_easyocr_status() -> Dict[str, object]:
    """Check whether easyocr is installed without importing heavy PyTorch weights at startup."""
    available = importlib.util.find_spec("easyocr") is not None
    if not available:
        return {
            "available": False,
            "languages": ["ben", "ben+eng", "eng"],
            "has_bengali": False,
            "message": "EasyOCR is not installed. Run 'pip install easyocr' to enable it.",
        }
    return {
        "available": True,
        "languages": ["ben", "ben+eng", "eng"],
        "has_bengali": True,
        "message": "EasyOCR ready (Bengali 'bn' & English 'en' supported; models download on first use).",
    }


def map_languages_to_easyocr(language: str) -> List[str]:
    """Translate Tesseract-style language codes (e.g. 'ben+eng') to EasyOCR codes (['bn', 'en'])."""
    codes = [part.strip().lower() for part in language.split("+") if part.strip()]
    mapped: List[str] = []
    for code in codes:
        easy_code = TESSERACT_TO_EASYOCR_LANG.get(code)
        if not easy_code:
            raise RuntimeError(
                f"Language '{code}' is not mapped for EasyOCR. Try 'ben', 'ben+eng', or 'eng'."
            )
        if easy_code not in mapped:
            mapped.append(easy_code)
    return mapped or ["bn"]


def ensure_easyocr_ready(language: str) -> None:
    """Verify EasyOCR is installed and the requested language codes are supported."""
    status = get_easyocr_status()
    if not status["available"]:
        raise RuntimeError(str(status["message"]))
    map_languages_to_easyocr(language)


def _get_or_create_reader(easy_langs: Sequence[str], force_cpu: bool = False) -> Any:
    """Lazily initialize and cache an EasyOCR Reader instance for a language set."""
    key = tuple(easy_langs)
    with _reader_lock:
        if not force_cpu:
            existing = _reader_cache.get(key)
            if existing is not None:
                return existing

        import easyocr
        import torch

        use_gpu = False if force_cpu else bool(
            torch.cuda.is_available()
            or (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        )
        try:
            reader = easyocr.Reader(list(easy_langs), gpu=use_gpu, verbose=False)
        except Exception:
            reader = easyocr.Reader(list(easy_langs), gpu=False, verbose=False)

        _reader_cache[key] = reader
        return reader


def extract_with_easyocr(
    image: np.ndarray,
    options: ConversionOptions,
) -> Tuple[str, Optional[float]]:
    """Run EasyOCR on a preprocessed page image and return structured text + average confidence."""
    easy_langs = map_languages_to_easyocr(options.language)
    reader = _get_or_create_reader(easy_langs)

    with _inference_lock:
        try:
            raw_results = reader.readtext(image, detail=1, paragraph=False)
        except RuntimeError as exc:
            if "mps" not in str(exc).lower() and "cuda" not in str(exc).lower():
                raise
            reader = _get_or_create_reader(easy_langs, force_cpu=True)
            raw_results = reader.readtext(image, detail=1, paragraph=False)

    return reconstruct_easyocr_text(raw_results, options)


def reconstruct_easyocr_text(
    raw_results: Sequence[Tuple[Any, str, float]],
    options: ConversionOptions,
) -> Tuple[str, Optional[float]]:
    """Sort EasyOCR boxes into reading-order lines/paragraphs and apply Bengali garbage cleanup."""
    from pdf_to_epub.ocr_engine import (
        _OcrToken,
        _filter_line_tokens,
        _is_bengali_only,
    )

    boxes = _normalize_boxes(raw_results)
    if not boxes:
        return "", None

    median_height = max(8.0, statistics.median(box.height for box in boxes))
    grouped_lines = _group_boxes_into_lines(boxes, median_height)
    bengali_only = _is_bengali_only(options.language)

    paragraphs: List[str] = []
    current_para_lines: List[str] = []
    prev_line_y_max: Optional[float] = None
    confidences: List[float] = []

    for line_boxes in grouped_lines:
        line_tokens: List[_OcrToken] = []
        for box in line_boxes:
            for part in box.text.split():
                clean_part = unicodedata.normalize("NFC", part.strip())
                if clean_part:
                    line_tokens.append(_OcrToken(word=clean_part, conf=box.conf))

        kept = _filter_line_tokens(line_tokens, options, bengali_only)
        if not kept:
            continue

        line_y_min = min(box.y_min for box in line_boxes)
        line_y_max = max(box.y_max for box in line_boxes)
        if (
            prev_line_y_max is not None
            and (line_y_min - prev_line_y_max) > median_height * PARAGRAPH_GAP_RATIO
            and current_para_lines
        ):
            paragraphs.append("\n".join(current_para_lines))
            current_para_lines = []

        current_para_lines.append(" ".join(tok.word for tok in kept))
        confidences.extend(tok.conf for tok in kept if tok.conf is not None)
        prev_line_y_max = line_y_max

    if current_para_lines:
        paragraphs.append("\n".join(current_para_lines))

    text = "\n\n".join(paragraphs)
    if options.filter_garbage:
        text = clean_ocr_page_output(text, bengali_only=bengali_only)

    avg_conf = round(sum(confidences) / len(confidences), 1) if confidences else None
    return text, avg_conf


def _normalize_boxes(
    raw_results: Sequence[Tuple[Any, str, float]],
) -> List[_DetectedBox]:
    """Convert EasyOCR quad detections into axis-aligned boxes with 0-100 confidence."""
    boxes: List[_DetectedBox] = []
    for item in raw_results:
        if len(item) < 3:
            continue
        bbox, raw_text, raw_conf = item[0], str(item[1]).strip(), float(item[2])
        if not raw_text:
            continue
        xs = [float(pt[0]) for pt in bbox]
        ys = [float(pt[1]) for pt in bbox]
        y_min, y_max = min(ys), max(ys)
        boxes.append(
            _DetectedBox(
                x_min=min(xs),
                y_min=y_min,
                y_max=y_max,
                y_center=(y_min + y_max) / 2.0,
                height=max(1.0, y_max - y_min),
                text=raw_text,
                conf=round(max(0.0, min(100.0, raw_conf * 100.0)), 1),
            )
        )
    return boxes


def _group_boxes_into_lines(
    boxes: List[_DetectedBox], median_height: float
) -> List[List[_DetectedBox]]:
    """Cluster detection boxes by vertical alignment and sort each line left-to-right."""
    sorted_boxes = sorted(boxes, key=lambda b: (b.y_center, b.x_min))
    y_tolerance = median_height * LINE_GROUP_Y_RATIO

    lines: List[List[_DetectedBox]] = []
    line_centers: List[float] = []

    for box in sorted_boxes:
        if not lines or abs(box.y_center - line_centers[-1]) > y_tolerance:
            lines.append([box])
            line_centers.append(box.y_center)
        else:
            lines[-1].append(box)
            line_centers[-1] = sum(b.y_center for b in lines[-1]) / len(lines[-1])

    for line in lines:
        line.sort(key=lambda b: b.x_min)
    return lines
