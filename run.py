"""Convenience entrypoint to launch the PDF to EPUB Web UI server."""

from __future__ import annotations

import sys
from pathlib import Path

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> None:
    """Start the FastAPI web server on http://127.0.0.1:8000."""
    uvicorn.run(
        "pdf_to_epub.app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        app_dir=str(SRC_DIR),
    )


if __name__ == "__main__":
    main()
