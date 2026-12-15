"""PDF page rendering and metadata extraction using PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Tuple

import cv2
import fitz
import numpy as np

from pdf_to_epub.config import DEFAULT_AUTHOR, DEFAULT_OCR_DPI, PREVIEW_DPI

PDF_POINTS_PER_INCH = 72.0
COVER_DPI = 150
JPEG_QUALITY = 85


@dataclass(frozen=True)
class PdfInfo:
    """Basic metadata extracted from an uploaded PDF file."""

    page_count: int
    title: str
    author: str


def inspect_pdf(pdf_path: Path) -> PdfInfo:
    """Open a PDF file and return its page count and basic metadata."""
    with fitz.open(pdf_path) as document:
        page_count = len(document)
        if page_count == 0:
            raise ValueError("The uploaded PDF contains no pages.")
        metadata = document.metadata or {}
        title = (metadata.get("title") or "").strip() or pdf_path.stem
        author = (metadata.get("author") or "").strip() or DEFAULT_AUTHOR
        return PdfInfo(page_count=page_count, title=title, author=author)


def render_page_bgr(pdf_path: Path, page_number: int, dpi: int = DEFAULT_OCR_DPI) -> np.ndarray:
    """Render a 1-indexed PDF page into an OpenCV BGR numpy array."""
    if page_number < 1:
        raise ValueError("Page number must be >= 1.")
    with fitz.open(pdf_path) as document:
        if page_number > len(document):
            raise IndexError(f"Page {page_number} out of range (1..{len(document)}).")
        return _pixmap_to_bgr(document[page_number - 1], dpi)


def render_page_gray(pdf_path: Path, page_number: int, dpi: int = DEFAULT_OCR_DPI) -> np.ndarray:
    """Render a 1-indexed PDF page directly into a 1-channel grayscale array (3x less memory)."""
    if page_number < 1:
        raise ValueError("Page number must be >= 1.")
    with fitz.open(pdf_path) as document:
        if page_number > len(document):
            raise IndexError(f"Page {page_number} out of range (1..{len(document)}).")
        return _pixmap_to_gray(document[page_number - 1], dpi)


def iter_pages_bgr(pdf_path: Path, dpi: int = DEFAULT_OCR_DPI) -> Iterator[Tuple[int, np.ndarray]]:
    """Lazily yield (1-indexed page_number, BGR image) pairs for every page in the PDF."""
    with fitz.open(pdf_path) as document:
        for index in range(len(document)):
            yield index + 1, _pixmap_to_bgr(document[index], dpi)


def render_page_png_bytes(pdf_path: Path, page_number: int, dpi: int = PREVIEW_DPI) -> bytes:
    """Render a 1-indexed PDF page directly to PNG bytes for browser preview."""
    image_bgr = render_page_bgr(pdf_path, page_number, dpi=dpi)
    return encode_image_png(image_bgr)


def render_cover_jpeg_bytes(pdf_path: Path, dpi: int = COVER_DPI) -> bytes:
    """Render page 1 of a PDF to JPEG bytes suitable for an EPUB cover."""
    image_bgr = render_page_bgr(pdf_path, 1, dpi=dpi)
    success, buffer = cv2.imencode(
        ".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    if not success:
        raise RuntimeError("Failed to encode PDF cover image as JPEG.")
    return buffer.tobytes()


def encode_image_png(image: np.ndarray) -> bytes:
    """Encode an OpenCV BGR or grayscale image into PNG bytes."""
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Failed to encode image as PNG.")
    return buffer.tobytes()


def _pixmap_to_bgr(page: fitz.Page, dpi: int) -> np.ndarray:
    """Convert a PyMuPDF Page to a 3-channel BGR OpenCV array."""
    scale = dpi / PDF_POINTS_PER_INCH
    matrix = fitz.Matrix(scale, scale)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    rgb = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, pixmap.n
    )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _pixmap_to_gray(page: fitz.Page, dpi: int) -> np.ndarray:
    """Convert a PyMuPDF Page directly to a 1-channel grayscale numpy array."""
    scale = dpi / PDF_POINTS_PER_INCH
    matrix = fitz.Matrix(scale, scale)
    pixmap = page.get_pixmap(matrix=matrix, colorspace=fitz.csGRAY, alpha=False)
    return np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width
    ).copy()
