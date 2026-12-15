"""Fast Tesseract OCR wrapper using in-memory BMP stdin piping and line-context filtering."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract

from pdf_to_epub.config import ConversionOptions, DEFAULT_LANGUAGE
from pdf_to_epub.easyocr_engine import (
    ensure_easyocr_ready,
    extract_with_easyocr,
    get_easyocr_status,
)
from pdf_to_epub.text_processor import clean_ocr_page_output

COMMON_TESSERACT_PATHS = (
    "/opt/homebrew/bin/tesseract",
    "/usr/local/bin/tesseract",
    "/usr/bin/tesseract",
)

GARBAGE_SYMBOL_TOKEN_PATTERN = re.compile(
    r"^[|~`^_=\\<>@#$%*¢£¥§©®°±×÷¬¤•†‡¶«»¦¨¯´¸]+$"
)
ORPHAN_BENGALI_COMBINING_PATTERN = re.compile(
    r"^[\u0981-\u0983\u09BC\u09BE-\u09C4\u09C7-\u09C8\u09CB-\u09CD\u09D7\u09E2-\u09E3]+$"
)
ALLOWED_PUNCTUATION_PATTERN = re.compile(
    r"^[।,.;:?!\-–—()\[\]\"'‘’“”/]+$"
)
HAS_BENGALI_BASE_LETTER_PATTERN = re.compile(r"[\u0985-\u09B9\u09DC-\u09DF]")
HAS_BENGALI_PATTERN = re.compile(r"[\u0980-\u09FF]")
HAS_DIGIT_PATTERN = re.compile(r"[0-9\u09E6-\u09EF]")

IN_LINE_WORD_FLOOR_CONFIDENCE = 5.0
ISOLATED_PUNCTUATION_MIN_CONFIDENCE = 45.0
TESSERACT_TIMEOUT_SECONDS = 120

_status_lock = threading.Lock()
_cached_status: Optional[Dict[str, object]] = None


@dataclass(frozen=True)
class OcrResult:
    """Extracted text and average word confidence for a single page."""

    text: str
    confidence: Optional[float]


@dataclass(frozen=True)
class _OcrToken:
    """Single recognized word token and its Tesseract confidence."""

    word: str
    conf: Optional[float]


def configure_tesseract_binary() -> Optional[str]:
    """Locate the tesseract binary in PATH or standard macOS/Linux directories."""
    found = shutil.which("tesseract")
    if found:
        pytesseract.pytesseract.tesseract_cmd = found
        return found
    for candidate in COMMON_TESSERACT_PATHS:
        if Path(candidate).is_file():
            pytesseract.pytesseract.tesseract_cmd = candidate
            return candidate
    return None


def get_tesseract_status(force_refresh: bool = False) -> Dict[str, object]:
    """Return cached installation status and available languages for UI diagnostics."""
    global _cached_status
    with _status_lock:
        if _cached_status is not None and not force_refresh:
            return dict(_cached_status)

    binary = configure_tesseract_binary()
    if not binary:
        return {
            "available": False,
            "binary": None,
            "languages": [DEFAULT_LANGUAGE, "ben+eng", "eng"],
            "has_bengali": False,
            "message": (
                "Tesseract OCR is not installed. Run 'brew install tesseract tesseract-lang' "
                "on macOS for Bengali (ben) support."
            ),
        }
    try:
        installed = sorted(
            lang
            for lang in pytesseract.get_languages(config="")
            if lang != "osd" and not lang.startswith("script/")
        )
    except Exception as exc:
        return {
            "available": False,
            "binary": binary,
            "languages": [DEFAULT_LANGUAGE, "ben+eng", "eng"],
            "has_bengali": False,
            "message": f"Tesseract failed to initialize: {exc}",
        }

    has_bengali = "ben" in installed
    languages = list(installed)
    if has_bengali and "eng" in installed:
        languages.insert(0, "ben+eng")
        languages.insert(0, "ben")
        languages = list(dict.fromkeys(languages))

    message = (
        "Tesseract OCR ready (Bengali supported)."
        if has_bengali
        else "Tesseract is installed, but Bengali ('ben') language data is missing. Run 'brew install tesseract-lang'."
    )
    status: Dict[str, object] = {
        "available": True,
        "binary": binary,
        "languages": languages or [DEFAULT_LANGUAGE],
        "has_bengali": has_bengali,
        "message": message,
    }
    with _status_lock:
        _cached_status = status
    return dict(status)


def ensure_tesseract_ready(language: str) -> None:
    """Verify Tesseract is installed and supports all requested language codes."""
    status = get_tesseract_status()
    if not status["available"]:
        raise RuntimeError(str(status["message"]))

    installed = {
        code
        for lang in status["languages"]
        for code in str(lang).split("+")
    }
    requested = [code.strip() for code in language.split("+") if code.strip()]
    missing = [code for code in requested if code not in installed]
    if missing:
        hint = (
            " Run 'brew install tesseract-lang' on macOS to install Bengali ('ben')."
            if "ben" in missing
            else ""
        )
        raise RuntimeError(
            f"Missing Tesseract language pack(s): {', '.join(missing)}. "
            f"Installed: {', '.join(sorted(installed))}.{hint}"
        )


def ensure_engine_ready(options: ConversionOptions) -> None:
    """Verify the selected OCR engine (Tesseract or EasyOCR) and language are ready."""
    if options.ocr_engine == "easyocr":
        ensure_easyocr_ready(options.language)
        return
    ensure_tesseract_ready(options.language)


def get_ocr_engines_status() -> Dict[str, Dict[str, object]]:
    """Return availability status for both Tesseract and EasyOCR."""
    return {
        "tesseract": get_tesseract_status(),
        "easyocr": get_easyocr_status(),
    }


def extract_text_from_image(
    image: np.ndarray,
    options: ConversionOptions,
    skip_ready_check: bool = False,
) -> OcrResult:
    """Run OCR using either Tesseract (BMP stdin pipe) or EasyOCR (cached PyTorch reader)."""
    if not skip_ready_check:
        ensure_engine_ready(options)

    if options.ocr_engine == "easyocr":
        text, confidence = extract_with_easyocr(image, options)
        return OcrResult(text=text, confidence=confidence)

    binary = str(get_tesseract_status().get("binary") or configure_tesseract_binary() or "tesseract")
    success, bmp_buffer = cv2.imencode(".bmp", image)
    if not success:
        raise RuntimeError("Failed to encode page image for Tesseract.")

    env = dict(os.environ)
    env["OMP_THREAD_LIMIT"] = "1"

    command = [
        binary,
        "stdin",
        "stdout",
        "-l",
        options.language,
        "--oem",
        str(options.tesseract_oem),
        "--psm",
        str(options.tesseract_psm),
        "tsv",
    ]
    completed = subprocess.run(
        command,
        input=bmp_buffer.tobytes(),
        capture_output=True,
        env=env,
        timeout=TESSERACT_TIMEOUT_SECONDS,
        check=False,
    )
    if completed.returncode != 0:
        err = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Tesseract failed (exit {completed.returncode}): {err}")

    tsv_data = _parse_tesseract_tsv(completed.stdout.decode("utf-8", errors="replace"))
    text, confidence = _reconstruct_text_and_confidence(tsv_data, options)
    if options.filter_garbage:
        bengali_only = _is_bengali_only(options.language)
        text = clean_ocr_page_output(text, bengali_only=bengali_only)
    return OcrResult(text=text, confidence=confidence)


def _parse_tesseract_tsv(tsv_output: str) -> Dict[str, List[object]]:
    """Parse raw Tesseract TSV stdout into column lists matching pytesseract's Dict format."""
    block_nums: List[int] = []
    par_nums: List[int] = []
    line_nums: List[int] = []
    confs: List[float] = []
    texts: List[str] = []

    lines = tsv_output.splitlines()
    for line in lines[1:]:
        parts = line.split("\t", 11)
        if len(parts) < 12:
            continue
        word = parts[11]
        if not word.strip():
            continue
        try:
            block_nums.append(int(parts[2]))
            par_nums.append(int(parts[3]))
            line_nums.append(int(parts[4]))
            confs.append(float(parts[10]))
            texts.append(word)
        except ValueError:
            continue

    return {
        "block_num": block_nums,
        "par_num": par_nums,
        "line_num": line_nums,
        "conf": confs,
        "text": texts,
    }


def _is_bengali_only(language: str) -> bool:
    """Return True when OCR language targets Bengali without English."""
    parts = {part.strip().lower() for part in language.split("+") if part.strip()}
    return "ben" in parts and "eng" not in parts


def _is_hard_garbage_token(
    token: _OcrToken, options: ConversionOptions, bengali_only: bool
) -> bool:
    """Identify tokens that are unambiguously scan noise regardless of surrounding line context."""
    word = token.word
    if GARBAGE_SYMBOL_TOKEN_PATTERN.match(word):
        return True

    if ORPHAN_BENGALI_COMBINING_PATTERN.match(word):
        return True

    if ALLOWED_PUNCTUATION_PATTERN.match(word):
        if token.conf is not None and token.conf < ISOLATED_PUNCTUATION_MIN_CONFIDENCE:
            return True
        return False

    if bengali_only and not HAS_BENGALI_PATTERN.search(word) and not HAS_DIGIT_PATTERN.search(word):
        return True

    return False


def _filter_line_tokens(
    raw_tokens: List[_OcrToken],
    options: ConversionOptions,
    bengali_only: bool,
) -> List[_OcrToken]:
    """Filter a single OCR line while preserving low-confidence real Bengali words inside valid lines."""
    if not options.filter_garbage:
        return raw_tokens

    candidates = [
        tok for tok in raw_tokens if not _is_hard_garbage_token(tok, options, bengali_only)
    ]
    if not candidates:
        return []

    scored = [tok.conf for tok in candidates if tok.conf is not None]
    line_avg_conf = (sum(scored) / len(scored)) if scored else 100.0
    strong_word_count = sum(
        1
        for tok in candidates
        if tok.conf is not None and tok.conf >= max(options.min_confidence, 40.0)
    )

    if options.min_confidence > 0 and line_avg_conf < options.min_confidence and strong_word_count == 0:
        return []

    kept: List[_OcrToken] = []
    for tok in candidates:
        if tok.conf is None:
            kept.append(tok)
            continue
        is_real_bengali = bool(HAS_BENGALI_BASE_LETTER_PATTERN.search(tok.word))
        if is_real_bengali and strong_word_count > 0:
            if tok.conf >= IN_LINE_WORD_FLOOR_CONFIDENCE:
                kept.append(tok)
            continue
        if tok.conf >= options.min_confidence:
            kept.append(tok)

    return kept


def _reconstruct_text_and_confidence(
    data: Dict[str, List[object]],
    options: ConversionOptions,
) -> Tuple[str, Optional[float]]:
    """Rebuild structured paragraphs and compute average confidence from Tesseract TSV data."""
    raw_blocks: Dict[Tuple[int, int], Dict[int, List[_OcrToken]]] = defaultdict(
        lambda: defaultdict(list)
    )
    bengali_only = _is_bengali_only(options.language)

    count = len(data.get("text", []))
    for index in range(count):
        raw_word = str(data["text"][index]).strip()
        if not raw_word:
            continue
        word = unicodedata.normalize("NFC", raw_word)

        conf_value: Optional[float] = None
        try:
            parsed = float(data["conf"][index])
            if parsed >= 0.0:
                conf_value = parsed
        except (TypeError, ValueError):
            pass

        block_num = int(data["block_num"][index])
        par_num = int(data["par_num"][index])
        line_num = int(data["line_num"][index])
        raw_blocks[(block_num, par_num)][line_num].append(
            _OcrToken(word=word, conf=conf_value)
        )

    paragraphs: List[str] = []
    confidences: List[float] = []
    for paragraph_key in sorted(raw_blocks.keys()):
        lines_map = raw_blocks[paragraph_key]
        lines: List[str] = []
        for line_key in sorted(lines_map.keys()):
            kept_tokens = _filter_line_tokens(
                lines_map[line_key], options, bengali_only
            )
            if not kept_tokens:
                continue
            lines.append(" ".join(tok.word for tok in kept_tokens))
            confidences.extend(tok.conf for tok in kept_tokens if tok.conf is not None)
        paragraph_text = "\n".join(lines)
        if paragraph_text:
            paragraphs.append(paragraph_text)

    avg_confidence = (
        round(sum(confidences) / len(confidences), 1) if confidences else None
    )
    return "\n\n".join(paragraphs), avg_confidence
