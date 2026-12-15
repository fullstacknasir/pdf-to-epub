"""Configuration constants and request models for PDF to EPUB conversion."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

DEFAULT_UPLOAD_DIR = Path("uploads")
PREVIEW_DPI = 150
DEFAULT_OCR_DPI = 300
MIN_OCR_DPI = 150
MAX_OCR_DPI = 600
DEFAULT_LANGUAGE = "ben"
DEFAULT_OCR_ENGINE = "tesseract"
DEFAULT_TESSERACT_PSM = 3
DEFAULT_TESSERACT_OEM = 3
DEFAULT_MIN_CONFIDENCE = 25.0
DEFAULT_WORKERS = max(1, min((os.cpu_count() or 4) - 2, 8))
DEFAULT_AUTHOR = "Unknown Author"
DEFAULT_TITLE = "Untitled Book"
MAX_UPLOAD_SIZE_MB = 100

OcrEngineName = Literal["tesseract", "easyocr"]
ThresholdMethod = Literal["otsu", "adaptive", "none"]
PageStatus = Literal["pending", "processing", "completed", "failed"]
JobStatus = Literal["idle", "running", "completed", "failed", "cancelled"]


class ConversionOptions(BaseModel):
    """User-configurable OpenCV preprocessing and OCR engine options."""

    ocr_engine: OcrEngineName = Field(default=DEFAULT_OCR_ENGINE)
    language: str = Field(default=DEFAULT_LANGUAGE, min_length=2, max_length=32)
    dpi: int = Field(default=DEFAULT_OCR_DPI, ge=MIN_OCR_DPI, le=MAX_OCR_DPI)
    workers: int = Field(default=DEFAULT_WORKERS, ge=1, le=16)
    threshold_method: ThresholdMethod = Field(default="none")
    denoise: bool = Field(default=True)
    deskew: bool = Field(default=True)
    remove_borders: bool = Field(default=True)
    filter_garbage: bool = Field(default=True)
    min_confidence: float = Field(default=DEFAULT_MIN_CONFIDENCE, ge=0.0, le=90.0)
    crop_top_percent: float = Field(default=0.0, ge=0.0, le=20.0)
    crop_bottom_percent: float = Field(default=0.0, ge=0.0, le=20.0)
    tesseract_psm: int = Field(default=DEFAULT_TESSERACT_PSM, ge=0, le=13)
    tesseract_oem: int = Field(default=DEFAULT_TESSERACT_OEM, ge=0, le=3)


class EpubExportOptions(BaseModel):
    """Metadata and formatting options for generated EPUB files."""

    title: Optional[str] = None
    author: Optional[str] = None
    language: str = Field(default=DEFAULT_LANGUAGE, min_length=2, max_length=16)
    include_cover: bool = Field(default=True)
    clean_text: bool = Field(default=True)


class PageTextUpdate(BaseModel):
    """Payload for saving manual text edits on a single page."""

    text: str
