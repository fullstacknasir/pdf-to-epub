"""Integration tests for FastAPI upload, page rendering, OCR flow, and EPUB export."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import fitz
from fastapi.testclient import TestClient

from pdf_to_epub import app as app_module
from pdf_to_epub.ocr_engine import OcrResult


def _create_sample_pdf_bytes() -> bytes:
    """Generate a 2-page PDF in memory using PyMuPDF."""
    doc = fitz.open()
    page1 = doc.new_page(width=595, height=842)
    page1.insert_text((72, 100), "Chapter 1", fontsize=20)
    page1.insert_text((72, 140), "Hello from page one of the test PDF.", fontsize=12)

    page2 = doc.new_page(width=595, height=842)
    page2.insert_text((72, 100), "Chapter 2", fontsize=20)
    page2.insert_text((72, 140), "Second page content for EPUB export.", fontsize=12)

    doc.set_metadata({"title": "Sample Book", "author": "Test Author"})
    data = doc.tobytes()
    doc.close()
    return data


def test_full_web_workflow_upload_preview_convert_and_download_epub(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(app_module, "ensure_tesseract_ready", lambda lang: None)
    call_counter = {"count": 0}

    def fake_ocr(image, options) -> OcrResult:
        call_counter["count"] += 1
        idx = call_counter["count"]
        return OcrResult(
            text=f"Chapter {idx}\n\nExtracted OCR text from page {idx}.",
            confidence=95.5,
        )

    monkeypatch.setattr(app_module, "extract_text_from_image", fake_ocr)

    test_app = app_module.create_app(upload_dir=tmp_path)
    client = TestClient(test_app)

    # 1. Serve Web UI
    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert "PDF to EPUB" in index_resp.text

    # 2. Upload PDF
    pdf_bytes = _create_sample_pdf_bytes()
    upload_resp = client.post(
        "/api/documents",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 200
    doc_data = upload_resp.json()
    doc_id = doc_data["doc_id"]
    assert doc_data["page_count"] == 2
    assert doc_data["title"] == "Sample Book"

    # 3. Render both original and OpenCV-preprocessed page images
    orig_img = client.get(f"/api/documents/{doc_id}/pages/1/image")
    assert orig_img.status_code == 200
    assert orig_img.headers["content-type"] == "image/png"
    assert orig_img.content.startswith(b"\x89PNG")

    cv_img = client.get(
        f"/api/documents/{doc_id}/pages/1/image?preprocessed=true&threshold_method=adaptive"
    )
    assert cv_img.status_code == 200
    assert cv_img.content.startswith(b"\x89PNG")

    # 4. Trigger OCR conversion and wait for completion
    convert_resp = client.post(
        f"/api/documents/{doc_id}/convert",
        json={"language": "eng", "dpi": 200, "workers": 1, "threshold_method": "otsu"},
    )
    assert convert_resp.status_code == 200

    deadline = time.time() + 10.0
    state = {}
    while time.time() < deadline:
        state = client.get(f"/api/documents/{doc_id}").json()
        if state["job_status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert state["job_status"] == "completed"
    assert state["processed_pages"] == 2
    assert "Extracted OCR text from page 1." in state["pages"][0]["text"]
    assert "Extracted OCR text from page 2." in state["pages"][1]["text"]

    # 5. Save manual text edit on page 1
    edit_resp = client.put(
        f"/api/documents/{doc_id}/pages/1/text",
        json={"text": "Chapter 1\n\nEdited first page text."},
    )
    assert edit_resp.status_code == 200
    assert edit_resp.json()["text"] == "Chapter 1\n\nEdited first page text."

    # 6. Export and validate EPUB download
    epub_resp = client.post(
        f"/api/documents/{doc_id}/epub",
        json={"title": "My Exported Book", "author": "Nasir", "include_cover": True},
    )
    assert epub_resp.status_code == 200
    assert epub_resp.headers["content-type"] == "application/epub+zip"
    assert "My_Exported_Book.epub" in epub_resp.headers["content-disposition"]

    with zipfile.ZipFile(io.BytesIO(epub_resp.content), "r") as archive:
        ch1 = next(name for name in archive.namelist() if name.endswith("chapter_001.xhtml"))
        assert "Edited first page text." in archive.read(ch1).decode("utf-8")


def test_bengali_title_epub_download_uses_utf8_content_disposition(
    tmp_path: Path, monkeypatch
) -> None:
    test_app = app_module.create_app(upload_dir=tmp_path)
    client = TestClient(test_app)

    pdf_bytes = _create_sample_pdf_bytes()
    doc_id = client.post(
        "/api/documents",
        files={"file": ("bangla.pdf", pdf_bytes, "application/pdf")},
    ).json()["doc_id"]

    client.put(
        f"/api/documents/{doc_id}/pages/1/text",
        json={"text": "প্রথম অধ্যায়\n\nবাংলা বইয়ের প্রথম পাতা।"},
    )

    epub_resp = client.post(
        f"/api/documents/{doc_id}/epub",
        json={
            "title": "পথের পাঁচালী",
            "author": "বিভূতিভূষণ বন্দ্যোপাধ্যায়",
            "language": "ben",
            "include_cover": False,
        },
    )
    assert epub_resp.status_code == 200
    assert "filename*=UTF-8''" in epub_resp.headers["content-disposition"]

    with zipfile.ZipFile(io.BytesIO(epub_resp.content), "r") as archive:
        ch1 = next(name for name in archive.namelist() if name.endswith("chapter_001.xhtml"))
        assert "বাংলা বইয়ের প্রথম পাতা।" in archive.read(ch1).decode("utf-8")


def test_health_and_convert_support_easyocr_engine_selection(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(app_module, "ensure_engine_ready", lambda opts: None)
    seen_engines = []

    def fake_ocr(image, options) -> OcrResult:
        seen_engines.append(options.ocr_engine)
        return OcrResult(text="বাংলা সহজ লেখা।", confidence=91.0)

    monkeypatch.setattr(app_module, "extract_text_from_image", fake_ocr)

    test_app = app_module.create_app(upload_dir=tmp_path)
    client = TestClient(test_app)

    health = client.get("/api/health").json()
    assert "tesseract" in health and "easyocr" in health

    pdf_bytes = _create_sample_pdf_bytes()
    doc_id = client.post(
        "/api/documents",
        files={"file": ("bangla.pdf", pdf_bytes, "application/pdf")},
    ).json()["doc_id"]

    convert_resp = client.post(
        f"/api/documents/{doc_id}/convert",
        json={"ocr_engine": "easyocr", "language": "ben", "dpi": 200},
    )
    assert convert_resp.status_code == 200
    assert convert_resp.json()["ocr_engine"] == "easyocr"
    assert convert_resp.json()["workers"] == 1

    deadline = time.time() + 10.0
    state = {}
    while time.time() < deadline:
        state = client.get(f"/api/documents/{doc_id}").json()
        if state["job_status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert state["job_status"] == "completed"
    assert seen_engines == ["easyocr", "easyocr"]
