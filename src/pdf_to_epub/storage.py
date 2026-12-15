"""Session storage for uploaded PDFs, OCR results, and SSE event broadcasting."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from pdf_to_epub.config import DEFAULT_UPLOAD_DIR, JobStatus, PageStatus
from pdf_to_epub.pdf_renderer import PdfInfo, inspect_pdf

SOURCE_PDF_FILENAME = "source.pdf"
STATE_FILENAME = "state.json"
PERSIST_EVERY_N_PAGES = 5


@dataclass
class PageResult:
    """Extraction state and OCR text for a single PDF page."""

    page_number: int
    status: PageStatus = "pending"
    text: str = ""
    confidence: Optional[float] = None
    error: Optional[str] = None


@dataclass
class DocumentSession:
    """In-memory representation of an uploaded PDF and its extraction progress."""

    doc_id: str
    filename: str
    pdf_path: Path
    page_count: int
    title: str
    author: str
    job_status: JobStatus = "idle"
    processed_pages: int = 0
    error: Optional[str] = None
    pages: Dict[int, PageResult] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        """Serialize high-level document metadata and job status."""
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page_count": self.page_count,
            "title": self.title,
            "author": self.author,
            "job_status": self.job_status,
            "processed_pages": self.processed_pages,
            "error": self.error,
        }

    def to_full_dict(self) -> Dict[str, Any]:
        """Serialize document metadata along with all page extraction results."""
        data = self.to_summary_dict()
        data["pages"] = [
            asdict(self.pages[number]) for number in range(1, self.page_count + 1)
        ]
        return data


class DocumentStore:
    """Thread-safe manager for uploaded PDF sessions and real-time SSE subscribers."""

    def __init__(self, base_dir: Path = DEFAULT_UPLOAD_DIR) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._sessions: Dict[str, DocumentSession] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._subscribers: Dict[str, List[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}

    def create_session(self, filename: str, pdf_bytes: bytes) -> DocumentSession:
        """Persist an uploaded PDF, inspect its pages, and register a new session."""
        doc_id = uuid.uuid4().hex[:12]
        doc_dir = self.base_dir / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = doc_dir / SOURCE_PDF_FILENAME
        pdf_path.write_bytes(pdf_bytes)

        try:
            info: PdfInfo = inspect_pdf(pdf_path)
        except Exception:
            shutil.rmtree(doc_dir, ignore_errors=True)
            raise

        clean_title = info.title if info.title != SOURCE_PDF_FILENAME.removesuffix(".pdf") else Path(filename).stem
        pages = {
            number: PageResult(page_number=number)
            for number in range(1, info.page_count + 1)
        }
        session = DocumentSession(
            doc_id=doc_id,
            filename=filename,
            pdf_path=pdf_path,
            page_count=info.page_count,
            title=clean_title or Path(filename).stem,
            author=info.author,
            pages=pages,
        )
        with self._lock:
            self._sessions[doc_id] = session
            self._persist_state(session)
        return session

    def get_session(self, doc_id: str) -> Optional[DocumentSession]:
        """Retrieve a session by ID, reloading from disk if needed."""
        with self._lock:
            session = self._sessions.get(doc_id)
            if session is not None:
                return session
            return self._load_session_from_disk(doc_id)

    def delete_session(self, doc_id: str) -> bool:
        """Remove a document session from memory and delete its stored files."""
        with self._lock:
            cancel_event = self._cancel_events.pop(doc_id, None)
            if cancel_event:
                cancel_event.set()
            removed = self._sessions.pop(doc_id, None) is not None
            self._subscribers.pop(doc_id, None)
        doc_dir = self.base_dir / doc_id
        if doc_dir.exists():
            shutil.rmtree(doc_dir, ignore_errors=True)
            removed = True
        return removed

    def mark_job_started(self, doc_id: str) -> threading.Event:
        """Reset page statuses, mark the extraction job as running, and return a cancel event."""
        cancel_event = threading.Event()
        with self._lock:
            session = self._require_session(doc_id)
            session.job_status = "running"
            session.processed_pages = 0
            session.error = None
            for page in session.pages.values():
                page.status = "pending"
                page.text = ""
                page.confidence = None
                page.error = None
            self._cancel_events[doc_id] = cancel_event
            self._persist_state(session)
        self.publish_event(doc_id, "job_started", {"total_pages": session.page_count})
        return cancel_event

    def request_cancel(self, doc_id: str) -> bool:
        """Signal an active extraction job to stop processing remaining pages."""
        with self._lock:
            event = self._cancel_events.get(doc_id)
            if event is None:
                return False
            event.set()
            return True

    def mark_page_processing(self, doc_id: str, page_number: int) -> None:
        """Update a single page status to processing and notify listeners."""
        with self._lock:
            session = self._require_session(doc_id)
            session.pages[page_number].status = "processing"
        self.publish_event(
            doc_id,
            "page_started",
            {"page_number": page_number, "total_pages": session.page_count},
        )

    def mark_page_completed(
        self,
        doc_id: str,
        page_number: int,
        text: str,
        confidence: Optional[float],
    ) -> None:
        """Store OCR output for a page, increment progress, and notify listeners."""
        with self._lock:
            session = self._require_session(doc_id)
            page = session.pages[page_number]
            page.status = "completed"
            page.text = text
            page.confidence = confidence
            page.error = None
            session.processed_pages += 1
            processed = session.processed_pages
            total = session.page_count
            if processed % PERSIST_EVERY_N_PAGES == 0 or processed == total:
                self._persist_state(session)
        self.publish_event(
            doc_id,
            "page_completed",
            {
                "page_number": page_number,
                "text": text,
                "confidence": confidence,
                "processed_pages": processed,
                "total_pages": total,
            },
        )

    def mark_page_failed(self, doc_id: str, page_number: int, error: str) -> None:
        """Record an extraction error for a specific page and notify listeners."""
        with self._lock:
            session = self._require_session(doc_id)
            page = session.pages[page_number]
            page.status = "failed"
            page.error = error
            session.processed_pages += 1
            processed = session.processed_pages
            total = session.page_count
            if processed % PERSIST_EVERY_N_PAGES == 0 or processed == total:
                self._persist_state(session)
        self.publish_event(
            doc_id,
            "page_failed",
            {
                "page_number": page_number,
                "error": error,
                "processed_pages": processed,
                "total_pages": total,
            },
        )

    def mark_job_finished(
        self, doc_id: str, error: Optional[str] = None, cancelled: bool = False
    ) -> None:
        """Mark the conversion job completed, cancelled, or failed and emit a terminal SSE event."""
        with self._lock:
            self._cancel_events.pop(doc_id, None)
            session = self._require_session(doc_id)
            if cancelled:
                session.job_status = "cancelled"
                session.error = None
            else:
                session.job_status = "failed" if error else "completed"
                session.error = error
            processed = session.processed_pages
            total = session.page_count
            self._persist_state(session)
        event_type = "job_cancelled" if cancelled else ("job_failed" if error else "job_completed")
        self.publish_event(
            doc_id,
            event_type,
            {"processed_pages": processed, "total_pages": total, "error": error},
        )

    def update_page_text(self, doc_id: str, page_number: int, text: str) -> PageResult:
        """Save user-edited text for a page."""
        with self._lock:
            session = self._require_session(doc_id)
            if page_number not in session.pages:
                raise IndexError(f"Page {page_number} out of range.")
            page = session.pages[page_number]
            page.text = text
            if page.status == "pending" and text.strip():
                page.status = "completed"
            self._persist_state(session)
            return page

    def subscribe(self, doc_id: str) -> asyncio.Queue:
        """Register an asyncio Queue to receive SSE events for a document."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._subscribers.setdefault(doc_id, []).append((loop, queue))
        return queue

    def unsubscribe(self, doc_id: str, queue: asyncio.Queue) -> None:
        """Remove an SSE subscriber queue when the client disconnects."""
        with self._lock:
            listeners = self._subscribers.get(doc_id, [])
            self._subscribers[doc_id] = [
                pair for pair in listeners if pair[1] is not queue
            ]

    def publish_event(self, doc_id: str, event_type: str, payload: Dict[str, Any]) -> None:
        """Broadcast an SSE event safely from worker threads to asyncio loops."""
        message = {"event": event_type, "data": payload}
        with self._lock:
            listeners = list(self._subscribers.get(doc_id, []))
        for loop, queue in listeners:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, message)

    def _require_session(self, doc_id: str) -> DocumentSession:
        session = self._sessions.get(doc_id) or self._load_session_from_disk(doc_id)
        if session is None:
            raise KeyError(f"Document '{doc_id}' not found.")
        return session

    def _persist_state(self, session: DocumentSession) -> None:
        state_path = session.pdf_path.parent / STATE_FILENAME
        state_path.write_text(
            json.dumps(session.to_full_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _load_session_from_disk(self, doc_id: str) -> Optional[DocumentSession]:
        doc_dir = self.base_dir / doc_id
        pdf_path = doc_dir / SOURCE_PDF_FILENAME
        state_path = doc_dir / STATE_FILENAME
        if not pdf_path.exists() or not state_path.exists():
            return None
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        pages = {
            item["page_number"]: PageResult(**item)
            for item in raw.get("pages", [])
        }
        session = DocumentSession(
            doc_id=raw["doc_id"],
            filename=raw["filename"],
            pdf_path=pdf_path,
            page_count=raw["page_count"],
            title=raw["title"],
            author=raw["author"],
            job_status=raw.get("job_status", "idle"),
            processed_pages=raw.get("processed_pages", 0),
            error=raw.get("error"),
            pages=pages,
        )
        self._sessions[doc_id] = session
        return session
