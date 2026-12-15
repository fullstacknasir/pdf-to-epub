"""FastAPI web server providing PDF upload, page preview, live OCR streaming, and EPUB download."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import AsyncGenerator, Optional, Set, Tuple
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from pdf_to_epub.config import (
    ConversionOptions,
    DEFAULT_UPLOAD_DIR,
    DEFAULT_WORKERS,
    EpubExportOptions,
    MAX_UPLOAD_SIZE_MB,
    PREVIEW_DPI,
    PageTextUpdate,
    ThresholdMethod,
)
from pdf_to_epub.epub_builder import build_epub_bytes
from pdf_to_epub.ocr_engine import (
    ensure_engine_ready,
    ensure_tesseract_ready,
    extract_text_from_image,
    get_ocr_engines_status,
    get_tesseract_status,
)
from pdf_to_epub.pdf_renderer import (
    encode_image_png,
    render_cover_jpeg_bytes,
    render_page_gray,
    render_page_png_bytes,
)
from pdf_to_epub.preprocessor import preprocess_for_ocr
from pdf_to_epub.storage import DocumentSession, DocumentStore
from pdf_to_epub.text_processor import structure_into_chapters

STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
PREVIEW_CACHE_MAX_ITEMS = 64
SSE_KEEPALIVE_SECONDS = 15.0


class PreviewImageCache:
    """Bounded LRU cache for rendered PDF/OpenCV preview PNGs."""

    def __init__(self, max_items: int = PREVIEW_CACHE_MAX_ITEMS) -> None:
        self._max_items = max_items
        self._lock = threading.Lock()
        self._items: OrderedDict[Tuple[object, ...], bytes] = OrderedDict()

    def get(self, key: Tuple[object, ...]) -> Optional[bytes]:
        with self._lock:
            value = self._items.get(key)
            if value is not None:
                self._items.move_to_end(key)
            return value

    def set(self, key: Tuple[object, ...], value: bytes) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self._max_items:
                self._items.popitem(last=False)

    def clear_document(self, doc_id: str) -> None:
        with self._lock:
            keys_to_remove = [key for key in self._items if key and key[0] == doc_id]
            for key in keys_to_remove:
                self._items.pop(key, None)


def create_app(upload_dir: Path = DEFAULT_UPLOAD_DIR) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(title="PDF to EPUB Converter", version="0.1.0")
    store = DocumentStore(base_dir=upload_dir)
    preview_cache = PreviewImageCache()

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def serve_index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Web UI assets not found.")
        return FileResponse(index_file)

    @app.get("/api/health")
    async def health_check() -> dict:
        engines = get_ocr_engines_status()
        return {
            "status": "ok",
            "cpu_count": os.cpu_count() or 4,
            "default_workers": DEFAULT_WORKERS,
            "tesseract": engines["tesseract"],
            "easyocr": engines["easyocr"],
            "engines": engines,
        }

    @app.post("/api/documents")
    async def upload_document(file: UploadFile = File(...)) -> dict:
        filename = (file.filename or "document.pdf").strip()
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

        pdf_bytes = await file.read()
        if not pdf_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(pdf_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"PDF exceeds maximum allowed size of {MAX_UPLOAD_SIZE_MB} MB.",
            )

        try:
            session = store.create_session(filename=filename, pdf_bytes=pdf_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid PDF file: {exc}") from exc
        return session.to_full_dict()

    @app.get("/api/documents/{doc_id}")
    async def get_document(doc_id: str) -> dict:
        session = _get_session_or_404(store, doc_id)
        return session.to_full_dict()

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str) -> dict:
        preview_cache.clear_document(doc_id)
        if not store.delete_session(doc_id):
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True, "doc_id": doc_id}

    @app.get("/api/documents/{doc_id}/pages/{page_number}/image")
    async def get_page_image(
        doc_id: str,
        page_number: int,
        preprocessed: bool = Query(default=False),
        threshold_method: ThresholdMethod = Query(default="none"),
        denoise: bool = Query(default=True),
        deskew: bool = Query(default=True),
        remove_borders: bool = Query(default=True),
        crop_top_percent: float = Query(default=0.0, ge=0.0, le=20.0),
        crop_bottom_percent: float = Query(default=0.0, ge=0.0, le=20.0),
    ) -> Response:
        session = _get_session_or_404(store, doc_id)
        _validate_page_number(session, page_number)

        cache_key = (
            doc_id,
            page_number,
            preprocessed,
            threshold_method if preprocessed else "",
            denoise if preprocessed else False,
            deskew if preprocessed else False,
            remove_borders if preprocessed else False,
            crop_top_percent if preprocessed else 0.0,
            crop_bottom_percent if preprocessed else 0.0,
        )
        cached = preview_cache.get(cache_key)
        if cached is not None:
            return Response(content=cached, media_type="image/png")

        if preprocessed:
            options = ConversionOptions(
                dpi=PREVIEW_DPI,
                threshold_method=threshold_method,
                denoise=denoise,
                deskew=deskew,
                remove_borders=remove_borders,
                crop_top_percent=crop_top_percent,
                crop_bottom_percent=crop_bottom_percent,
            )
            page_gray = render_page_gray(session.pdf_path, page_number, dpi=PREVIEW_DPI)
            processed = preprocess_for_ocr(page_gray, options)
            png_bytes = encode_image_png(processed)
        else:
            png_bytes = render_page_png_bytes(
                session.pdf_path, page_number, dpi=PREVIEW_DPI
            )

        preview_cache.set(cache_key, png_bytes)
        return Response(content=png_bytes, media_type="image/png")

    @app.post("/api/documents/{doc_id}/convert")
    async def start_conversion(
        doc_id: str, options: Optional[ConversionOptions] = None
    ) -> dict:
        session = _get_session_or_404(store, doc_id)
        if session.job_status == "running":
            raise HTTPException(
                status_code=409, detail="Conversion is already running for this document."
            )

        active_options = options or ConversionOptions()
        try:
            if active_options.ocr_engine == "tesseract":
                ensure_tesseract_ready(active_options.language)
            else:
                ensure_engine_ready(active_options)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        effective_workers = (
            1 if active_options.ocr_engine == "easyocr" else active_options.workers
        )
        cancel_event = store.mark_job_started(doc_id)
        worker = threading.Thread(
            target=_run_ocr_job,
            args=(store, doc_id, active_options, cancel_event),
            daemon=True,
        )
        worker.start()
        return {
            "started": True,
            "doc_id": doc_id,
            "total_pages": session.page_count,
            "ocr_engine": active_options.ocr_engine,
            "workers": effective_workers,
        }

    @app.post("/api/documents/{doc_id}/cancel")
    async def cancel_conversion(doc_id: str) -> dict:
        _get_session_or_404(store, doc_id)
        cancelled = store.request_cancel(doc_id)
        return {"cancelled": cancelled, "doc_id": doc_id}

    @app.get("/api/documents/{doc_id}/events")
    async def stream_events(doc_id: str, request: Request) -> StreamingResponse:
        _get_session_or_404(store, doc_id)
        queue = store.subscribe(doc_id)

        async def event_generator() -> AsyncGenerator[str, None]:
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        message = await asyncio.wait_for(
                            queue.get(), timeout=SSE_KEEPALIVE_SECONDS
                        )
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue

                    event_name = message["event"]
                    payload = json.dumps(message["data"], ensure_ascii=False)
                    yield f"event: {event_name}\ndata: {payload}\n\n"
            finally:
                store.unsubscribe(doc_id, queue)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.put("/api/documents/{doc_id}/pages/{page_number}/text")
    async def update_page_text(
        doc_id: str, page_number: int, body: PageTextUpdate
    ) -> dict:
        session = _get_session_or_404(store, doc_id)
        _validate_page_number(session, page_number)
        updated = store.update_page_text(doc_id, page_number, body.text)
        return {
            "page_number": updated.page_number,
            "status": updated.status,
            "text": updated.text,
            "confidence": updated.confidence,
        }

    @app.post("/api/documents/{doc_id}/epub")
    async def export_epub(
        doc_id: str, options: Optional[EpubExportOptions] = None
    ) -> Response:
        session = _get_session_or_404(store, doc_id)
        export_opts = options or EpubExportOptions()

        ordered_texts = [
            session.pages[number].text for number in range(1, session.page_count + 1)
        ]
        if not any(text.strip() for text in ordered_texts):
            raise HTTPException(
                status_code=400,
                detail="No extracted text is available yet. Run Convert first.",
            )

        title = (export_opts.title or session.title).strip() or session.title
        author = (export_opts.author or session.author).strip() or session.author
        chapters = structure_into_chapters(
            ordered_texts,
            clean_text=export_opts.clean_text,
            fallback_title=title,
        )
        cover_bytes = (
            render_cover_jpeg_bytes(session.pdf_path)
            if export_opts.include_cover
            else None
        )
        epub_bytes = build_epub_bytes(
            chapters=chapters,
            title=title,
            author=author,
            language=export_opts.language,
            cover_jpeg=cover_bytes,
        )
        ascii_filename, utf8_filename = _build_download_filenames(title)
        content_disposition = (
            f'attachment; filename="{ascii_filename}"; '
            f"filename*=UTF-8''{quote(utf8_filename)}"
        )
        return Response(
            content=epub_bytes,
            media_type="application/epub+zip",
            headers={"Content-Disposition": content_disposition},
        )

    return app


def _get_session_or_404(store: DocumentStore, doc_id: str) -> DocumentSession:
    session = store.get_session(doc_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return session


def _validate_page_number(session: DocumentSession, page_number: int) -> None:
    if page_number < 1 or page_number > session.page_count:
        raise HTTPException(
            status_code=404,
            detail=f"Page {page_number} out of range (1..{session.page_count}).",
        )


def _process_single_page(
    store: DocumentStore,
    doc_id: str,
    pdf_path: Path,
    page_number: int,
    options: ConversionOptions,
    cancel_event: threading.Event,
) -> None:
    """Render, preprocess, and OCR a single page inside a worker thread."""
    if cancel_event.is_set():
        return
    store.mark_page_processing(doc_id, page_number)
    try:
        page_gray = render_page_gray(pdf_path, page_number, dpi=options.dpi)
        processed = preprocess_for_ocr(page_gray, options)
        result = extract_text_from_image(processed, options)
        store.mark_page_completed(doc_id, page_number, result.text, result.confidence)
    except Exception as page_exc:
        store.mark_page_failed(doc_id, page_number, str(page_exc))


def _run_ocr_job(
    store: DocumentStore,
    doc_id: str,
    options: ConversionOptions,
    cancel_event: threading.Event,
) -> None:
    """Process all pages in parallel across CPU cores using a bounded sliding window."""
    session = store.get_session(doc_id)
    if session is None:
        return

    worker_count = (
        1
        if options.ocr_engine == "easyocr"
        else max(1, min(options.workers, session.page_count))
    )
    max_in_flight = worker_count * 2
    pdf_path = session.pdf_path

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
            in_flight: Set[concurrent.futures.Future] = set()
            for page_number in range(1, session.page_count + 1):
                if cancel_event.is_set():
                    break
                future = executor.submit(
                    _process_single_page,
                    store,
                    doc_id,
                    pdf_path,
                    page_number,
                    options,
                    cancel_event,
                )
                in_flight.add(future)
                if len(in_flight) >= max_in_flight:
                    done, in_flight = concurrent.futures.wait(
                        in_flight,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for finished in done:
                        finished.result()

            for finished in concurrent.futures.as_completed(in_flight):
                finished.result()

        store.mark_job_finished(doc_id, cancelled=cancel_event.is_set())
    except Exception as exc:
        store.mark_job_finished(doc_id, error=str(exc))


def _build_download_filenames(name: str) -> Tuple[str, str]:
    """Return (ascii_fallback_filename, utf8_unicode_filename) both ending in .epub."""
    unicode_stem = re.sub(r'[\\/:*?"<>|\r\n]+', "", name).strip()
    unicode_stem = re.sub(r"\s+", "_", unicode_stem)[:80] or "book"
    ascii_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", unicode_stem).strip("_")[:80] or "book"
    return f"{ascii_stem}.epub", f"{unicode_stem}.epub"


app = create_app()
