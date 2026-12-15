# PDF to EPUB Converter (Web UI + OpenCV + Tesseract OCR)

A Python web application that lets you upload a PDF, view it page by page, run **OpenCV + Tesseract OCR** extraction with live side-by-side extracted text preview, and download the result as a clean **`.epub`** e-book.

> **Status:** Implemented — backend, OpenCV + Tesseract OCR pipeline, EPUB3 exporter, split-pane Web UI, and automated tests are complete.

---

## 1. User Workflow & UI Design

1. **Upload PDF:** Upload a `.pdf` file using drag-and-drop or a file picker in the Web UI.
2. **Page-by-Page Preview (Left Pane):** Immediately view the uploaded PDF page by page with Previous/Next navigation, page jump, and zoom controls.
3. **Convert & Live Extraction (Right Pane):** Click **Convert** to run OpenCV preprocessing and Tesseract OCR. Extracted text streams in page by page on the right side (synced with the currently viewed page on the left), with the ability to review or edit any page's text.
4. **Download EPUB:** Click the **EPUB Download icon button** in the toolbar to compile the extracted text into a formatted `.epub` file and download it directly in the browser.

### Wireframe Layout

```text
+------------------------------------------------------------------------------+
| [PDF to EPUB]   [Upload PDF]  [Lang: eng v] [Settings]   [Convert] [⬇ EPUB]  |
| Progress: [████████░░░░░░░░] Extracting page 4 of 10...                      |
+--------------------------------------+---------------------------------------+
|  LEFT PANE: PDF Page Viewer          |  RIGHT PANE: Extracted Text           |
|  [< Prev]  Page 4 / 10  [Next >]     |  Status: Extracted (96% conf.)        |
|  [Zoom -/+]  [View: Original|OpenCV] |                                       |
|                                      |  Chapter 1                            |
|     +--------------------------+     |                                       |
|     |                          |     |  It was a bright cold day in April,   |
|     |   Rendered PDF Page 4    |     |  and the clocks were striking         |
|     |                          |     |  thirteen...                          |
|     |                          |     |                                       |
|     +--------------------------+     |  (Editable text synced to Page 4)     |
+--------------------------------------+---------------------------------------+
```

---

## 2. System Architecture & Pipeline

```mermaid
flowchart LR
    UI[Web UI<br/>Split-Pane Viewer] -->|Upload PDF| API[FastAPI Backend]
    API -->|Render Pages| PDF[PyMuPDF<br/>Page Renderer]
    PDF -->|Page Images| UI
    UI -->|Click Convert| API
    API -->|Page Image| CV[OpenCV Preprocessor<br/>Grayscale, Denoise, Deskew, Threshold]
    CV -->|Clean Image| OCR[Tesseract OCR<br/>pytesseract]
    OCR -->|SSE Live Stream| UI
    UI -->|Click Download EPUB| API
    API -->|Clean & Structure| TXT[Text Post-Processor<br/>De-hyphenate, Paragraphs, Chapters]
    TXT --> EPUB[EbookLib<br/>EPUB3 Builder]
    EPUB -->|.epub Download| UI
```

---

## 3. Technology Stack

### System Dependencies
| Tool | Purpose | macOS Install |
| --- | --- | --- |
| **Python 3.9+** | Backend runtime | Pre-installed / Homebrew |
| **Tesseract OCR** | Optical Character Recognition engine | `brew install tesseract` |
| **Tesseract Language Packs** *(optional)* | Non-English OCR (e.g., `ben`, `ara`, `fra`) | `brew install tesseract-lang` |

> **PDF Rendering Choice:** We use **PyMuPDF (`pymupdf`)** to render PDF pages directly to PNG/NumPy arrays without requiring a separate system `poppler` installation.

### Backend (Python)
- `fastapi` & `uvicorn` — Web server, REST API, static frontend serving, and Server-Sent Events (SSE) for real-time OCR progress
- `python-multipart` — Handling PDF file uploads in FastAPI
- `pymupdf` (`fitz`) — Fast PDF-to-image rendering, page counting, and metadata/cover extraction
- `opencv-python` — Image preprocessing (grayscale, denoising, deskewing, Otsu/adaptive thresholding)
- `numpy` — Image array manipulation
- `pytesseract` — Python wrapper for Tesseract OCR
- `Pillow` — Image format encoding (PNG previews & EPUB cover image)
- `EbookLib` — Standards-compliant EPUB3 generation (chapters, TOC, CSS, metadata)
- `pytest` & `httpx` — Backend & API testing

### Frontend (Web UI)
- **HTML5 + Tailwind CSS + Vanilla JavaScript** served directly by FastAPI (zero Node.js build setup — runs with a single Python command)
- **Split-pane layout** synchronizing the PDF page viewer (left) and extracted text editor (right)
- **EventSource (SSE)** client to receive live page-by-page OCR updates as each page finishes
- **Material / SVG icons** including the dedicated **EPUB Download icon button**

---

## 4. Proposed Project Structure

```text
pdf_extractor/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── src/
│   └── pdf_to_epub/
│       ├── __init__.py
│       ├── config.py           # OCR, OpenCV, and EPUB configuration models
│       ├── pdf_renderer.py     # PDF -> high-DPI images, page count, metadata/cover
│       ├── preprocessor.py     # OpenCV preprocessing (grayscale, denoise, deskew, threshold)
│       ├── ocr_engine.py       # Tesseract OCR wrapper + confidence scoring
│       ├── text_processor.py   # De-hyphenation, paragraph merging, chapter splitting
│       ├── epub_builder.py     # EbookLib EPUB3 builder (XHTML, CSS, TOC, cover)
│       ├── storage.py          # Manages uploaded PDF sessions, cached images & OCR results
│       ├── app.py              # FastAPI app, REST endpoints & SSE streaming
│       └── static/
│           ├── index.html      # Split-pane Web UI (Upload, PDF viewer, Text pane, EPUB button)
│           └── app.js          # Frontend state, page navigation, SSE updates & download logic
├── tests/
│   ├── test_preprocessor.py
│   ├── test_ocr_engine.py
│   ├── test_text_processor.py
│   ├── test_epub_builder.py
│   └── test_api.py
└── uploads/                    # Temporary local session storage (gitignored)
```

---

## 5. Backend API Design

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/` | Serves the Web UI (`index.html`). |
| `POST` | `/api/documents` | Uploads a PDF, creates a `doc_id` session, and returns `{ doc_id, filename, page_count, metadata }`. |
| `GET` | `/api/documents/{doc_id}/pages/{page_num}/image` | Returns rendered PNG of the requested page (`1`-indexed). Supports `?preprocessed=true` to inspect the OpenCV-processed image. |
| `POST` | `/api/documents/{doc_id}/convert` | Starts background OCR extraction (OpenCV + Tesseract) across all pages using the selected options (`lang`, `dpi`, `deskew`, `denoise`, `threshold_method`). |
| `GET` | `/api/documents/{doc_id}/events` | **Server-Sent Events (SSE)** stream sending real-time `page_started`, `page_completed` (with extracted text & confidence), `job_completed`, and `error` events. |
| `GET` | `/api/documents/{doc_id}/text` | Returns all extracted page texts and current conversion status for the document. |
| `PUT` | `/api/documents/{doc_id}/pages/{page_num}/text` | Saves optional user edits made in the right-hand text pane before EPUB export. |
| `POST` | `/api/documents/{doc_id}/epub` | Cleans text, detects chapters, builds the `.epub` with `EbookLib`, and returns the downloadable `application/epub+zip` file. |
| `DELETE` | `/api/documents/{doc_id}` | Deletes temporary PDF, rendered cache, and session data. |

---

## 6. Core Processing Modules

### 6.1 `pdf_renderer.py` — PDF Page Renderer
- Renders individual pages on demand at preview DPI (e.g., `150 DPI` for fast browser display) and OCR DPI (`300 DPI` for accurate Tesseract extraction).
- Extracts existing PDF metadata (title, author) to pre-fill EPUB settings, plus optional page-1 cover image.

### 6.2 `preprocessor.py` — OpenCV Image Preprocessing
Modular OpenCV pipeline applied before OCR:
1. **Grayscale Conversion:** `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)`
2. **Optional Margin Crop:** Strip scanning borders or repeating headers/footers.
3. **Denoising:** `cv2.fastNlMeansDenoising` / median blur for noisy scans.
4. **Deskewing:** Detect skew angle and straighten tilted pages with `cv2.warpAffine`.
5. **Binarization / Thresholding:** Otsu (`cv2.THRESH_OTSU`) for clean scans or Adaptive Gaussian (`cv2.adaptiveThreshold`) for uneven lighting/shadows.

### 6.3 `ocr_engine.py` — Tesseract OCR Engine
- Checks that the `tesseract` binary and chosen language pack are installed and returns a clear UI error if missing.
- Extracts text + average confidence score via `pytesseract` (`--oem 3`, configurable `--psm`).
- Runs inside a background worker thread/process so FastAPI stays responsive while streaming page-by-page updates to the browser.

### 6.4 `text_processor.py` — Text Cleaning & Chapter Detection
- Repairs hyphenated line breaks (`exam-\nple` → `example`).
- Reconstructs paragraphs from hard-wrapped OCR lines.
- Filters stray page numbers / repeated headers & footers.
- Detects chapter headings (regex patterns or fallback section grouping) and safely escapes HTML characters.

### 6.5 `epub_builder.py` — EPUB Generator
- Uses `EbookLib` to package metadata (title, author, language), optional cover image, clean XHTML chapters, reader-friendly CSS, and Table of Contents (NCX + Nav).
- Returns valid `.epub` bytes streamed directly to the user's browser download.

---

## 7. Implementation Roadmap

### Phase 1: Project Setup & Core Dependencies
- [x] Create project directory structure (`src/pdf_to_epub/`, `static/`, `tests/`)
- [x] Create `requirements.txt`, `pyproject.toml`, and `.gitignore`
- [x] Create Python virtual environment and install dependencies (`brew install tesseract` required for live OCR)

### Phase 2: PDF Rendering, OpenCV Preprocessing & Tesseract OCR
- [x] Implement `config.py` and `storage.py` (session storage for uploaded PDFs and page results)
- [x] Implement `pdf_renderer.py` (on-demand preview & 300 DPI OCR rendering + metadata extraction)
- [x] Implement `preprocessor.py` (OpenCV grayscale, denoise, deskew, Otsu/adaptive thresholding)
- [x] Implement `ocr_engine.py` (Tesseract wrapper with confidence scores)
- [x] Write unit tests for preprocessing

### Phase 3: Text Post-Processing & EPUB Generation
- [x] Implement `text_processor.py` (de-hyphenation, paragraph reconstruction, chapter splitting)
- [x] Implement `epub_builder.py` (EbookLib `.epub` creation with TOC, CSS, metadata, cover)
- [x] Write unit tests verifying cleaned text and valid `.epub` archive output

### Phase 4: FastAPI Backend & SSE Streaming
- [x] Implement `app.py` with upload, page image serving, background OCR conversion, SSE progress stream, text editing, and `.epub` download endpoints
- [x] Write API integration tests using `pytest` + `httpx`

### Phase 5: Split-Pane Web UI
- [x] Build `static/index.html` and `static/app.js`:
  - Drag-and-drop PDF upload
  - Left pane: page-by-page PDF viewer (Prev/Next, page jump, zoom, Original vs. OpenCV preview toggle)
  - Right pane: live-updating extracted text synced to the current page (with inline editing)
  - Top toolbar: OCR/OpenCV settings, **Convert** button with progress bar, and **EPUB Download icon button**

### Phase 6: End-to-End Verification
- [x] Automated unit & API integration tests passing (`pytest -v`)
- [ ] Install Tesseract locally (`brew install tesseract`) and run live OCR on your own PDFs

---

## 8. Quick Start (Bengali Books)

```bash
# 1. Install Tesseract OCR + Bengali language pack (macOS)
brew install tesseract tesseract-lang

# Tip for higher Bengali conjunct (যুক্তবর্ণ) OCR accuracy:
# You can replace ben.traineddata with the tessdata_best model from:
# https://github.com/tesseract-ocr/tessdata_best/raw/main/ben.traineddata
# into $(brew --prefix)/share/tessdata/ben.traineddata

# 2. Activate the Python virtual environment
source .venv/bin/activate

# 3. Run the Web UI
python run.py
# Or: uvicorn --app-dir src pdf_to_epub.app:app --reload --port 8000
# Open http://127.0.0.1:8000 in your browser
```
