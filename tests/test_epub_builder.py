"""Unit tests for EPUB3 generation."""

from __future__ import annotations

import io
import zipfile

from PIL import Image

from pdf_to_epub.epub_builder import build_epub_bytes
from pdf_to_epub.text_processor import Chapter


def _sample_cover_jpeg() -> bytes:
    image = Image.new("RGB", (200, 300), color=(40, 60, 120))
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    return buf.getvalue()


def test_build_epub_bytes_produces_valid_archive_with_chapters_and_cover() -> None:
    chapters = [
        Chapter(title="Chapter 1", paragraphs=["Hello <world> & friends."]),
        Chapter(title="Chapter 2", paragraphs=["Second chapter paragraph."]),
    ]
    epub_bytes = build_epub_bytes(
        chapters=chapters,
        title="Test Book",
        author="Jane Doe",
        language="eng",
        cover_jpeg=_sample_cover_jpeg(),
    )

    with zipfile.ZipFile(io.BytesIO(epub_bytes), "r") as archive:
        names = set(archive.namelist())
        assert "mimetype" in names
        assert archive.read("mimetype") == b"application/epub+zip"
        assert any(name.endswith("chapter_001.xhtml") for name in names)
        assert any(name.endswith("chapter_002.xhtml") for name in names)
        assert any(name.endswith("cover.jpg") for name in names)

        ch1_name = next(name for name in names if name.endswith("chapter_001.xhtml"))
        ch1_content = archive.read(ch1_name).decode("utf-8")
        assert "Hello &lt;world&gt; &amp; friends." in ch1_content


def test_build_epub_bytes_supports_bengali_content_and_metadata() -> None:
    chapters = [
        Chapter(title="প্রথম অধ্যায়", paragraphs=["পথের পাঁচালী একটি কালজয়ী বাংলা উপন্যাস।"]),
    ]
    epub_bytes = build_epub_bytes(
        chapters=chapters,
        title="পথের পাঁচালী",
        author="বিভূতিভূষণ বন্দ্যোপাধ্যায়",
        language="ben+eng",
    )

    with zipfile.ZipFile(io.BytesIO(epub_bytes), "r") as archive:
        names = set(archive.namelist())
        opf_name = next(name for name in names if name.endswith(".opf"))
        opf_content = archive.read(opf_name).decode("utf-8")
        assert "<dc:language>bn</dc:language>" in opf_content
        assert "পথের পাঁচালী" in opf_content

        ch1_name = next(name for name in names if name.endswith("chapter_001.xhtml"))
        ch1_content = archive.read(ch1_name).decode("utf-8")
        assert "পথের পাঁচালী একটি কালজয়ী বাংলা উপন্যাস।" in ch1_content
