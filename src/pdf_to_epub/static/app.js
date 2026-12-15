(() => {
  const ZOOM_MIN = 50;
  const ZOOM_MAX = 200;
  const ZOOM_STEP = 15;
  const SAVE_DEBOUNCE_MS = 500;

  const state = {
    docId: null,
    filename: "",
    pageCount: 0,
    currentPage: 1,
    zoomPercent: 100,
    showPreprocessed: false,
    textViewMode: "current", // "current" | "all"
    jobStatus: "idle",
    pages: new Map(), // pageNumber -> { page_number, status, text, confidence, error }
    eventSource: null,
    saveTimer: null,
    engines: {
      tesseract: { available: false, has_bengali: false, languages: ["ben", "ben+eng", "eng"], message: "" },
      easyocr: { available: false, has_bengali: false, languages: ["ben", "ben+eng", "eng"], message: "" },
    },
    defaultWorkers: 4,
    jobStartedAtMs: 0,
  };

  const elements = {
    pdfFileInput: document.getElementById("pdfFileInput"),
    dropZone: document.getElementById("dropZone"),
    uploadSection: document.getElementById("uploadSection"),
    workspaceSection: document.getElementById("workspaceSection"),
    metadataBar: document.getElementById("metadataBar"),
    bookTitleInput: document.getElementById("bookTitleInput"),
    bookAuthorInput: document.getElementById("bookAuthorInput"),
    engineSelect: document.getElementById("engineSelect"),
    settingsToggleBtn: document.getElementById("settingsToggleBtn"),
    settingsPanel: document.getElementById("settingsPanel"),
    langSelect: document.getElementById("langSelect"),
    dpiSelect: document.getElementById("dpiSelect"),
    workersSelect: document.getElementById("workersSelect"),
    thresholdSelect: document.getElementById("thresholdSelect"),
    psmSelect: document.getElementById("psmSelect"),
    minConfidenceSelect: document.getElementById("minConfidenceSelect"),
    cropTopInput: document.getElementById("cropTopInput"),
    cropBottomInput: document.getElementById("cropBottomInput"),
    removeBordersCheckbox: document.getElementById("removeBordersCheckbox"),
    filterGarbageCheckbox: document.getElementById("filterGarbageCheckbox"),
    denoiseCheckbox: document.getElementById("denoiseCheckbox"),
    deskewCheckbox: document.getElementById("deskewCheckbox"),
    coverCheckbox: document.getElementById("coverCheckbox"),
    convertBtn: document.getElementById("convertBtn"),
    convertBtnLabel: document.getElementById("convertBtnLabel"),
    stopBtn: document.getElementById("stopBtn"),
    downloadEpubBtn: document.getElementById("downloadEpubBtn"),
    progressContainer: document.getElementById("progressContainer"),
    progressText: document.getElementById("progressText"),
    progressPercent: document.getElementById("progressPercent"),
    progressBar: document.getElementById("progressBar"),
    alertBanner: document.getElementById("alertBanner"),
    prevPageBtn: document.getElementById("prevPageBtn"),
    nextPageBtn: document.getElementById("nextPageBtn"),
    pageNumberInput: document.getElementById("pageNumberInput"),
    totalPagesLabel: document.getElementById("totalPagesLabel"),
    viewOriginalBtn: document.getElementById("viewOriginalBtn"),
    viewOpenCvBtn: document.getElementById("viewOpenCvBtn"),
    zoomOutBtn: document.getElementById("zoomOutBtn"),
    zoomInBtn: document.getElementById("zoomInBtn"),
    zoomLabel: document.getElementById("zoomLabel"),
    pdfPageImage: document.getElementById("pdfPageImage"),
    imageLoadingSpinner: document.getElementById("imageLoadingSpinner"),
    textPaneTitle: document.getElementById("textPaneTitle"),
    pageStatusBadge: document.getElementById("pageStatusBadge"),
    saveIndicator: document.getElementById("saveIndicator"),
    modeCurrentPageBtn: document.getElementById("modeCurrentPageBtn"),
    modeAllPagesBtn: document.getElementById("modeAllPagesBtn"),
    copyTextBtn: document.getElementById("copyTextBtn"),
    extractedTextArea: document.getElementById("extractedTextArea"),
    footerStatus: document.getElementById("footerStatus"),
    tesseractFooter: document.getElementById("tesseractFooter"),
  };

  init();

  function init() {
    bindEvents();
    checkHealth();
  }

  function bindEvents() {
    elements.pdfFileInput.addEventListener("change", (event) => {
      const file = event.target.files?.[0];
      if (file) uploadPdf(file);
      event.target.value = "";
    });

    elements.dropZone.addEventListener("click", () => elements.pdfFileInput.click());
    elements.dropZone.addEventListener("dragover", (event) => {
      event.preventDefault();
      elements.dropZone.classList.add("border-indigo-500", "bg-indigo-50/40");
    });
    elements.dropZone.addEventListener("dragleave", () => {
      elements.dropZone.classList.remove("border-indigo-500", "bg-indigo-50/40");
    });
    elements.dropZone.addEventListener("drop", (event) => {
      event.preventDefault();
      elements.dropZone.classList.remove("border-indigo-500", "bg-indigo-50/40");
      const file = event.dataTransfer?.files?.[0];
      if (file) uploadPdf(file);
    });

    elements.engineSelect.addEventListener("change", () => {
      syncEngineUi();
    });

    elements.settingsToggleBtn.addEventListener("click", () => {
      elements.settingsPanel.classList.toggle("hidden");
    });

    elements.convertBtn.addEventListener("click", startConversion);
    elements.stopBtn.addEventListener("click", cancelConversion);
    elements.downloadEpubBtn.addEventListener("click", downloadEpub);

    elements.prevPageBtn.addEventListener("click", () => goToPage(state.currentPage - 1));
    elements.nextPageBtn.addEventListener("click", () => goToPage(state.currentPage + 1));
    elements.pageNumberInput.addEventListener("change", () => {
      const target = Number.parseInt(elements.pageNumberInput.value, 10);
      goToPage(Number.isNaN(target) ? state.currentPage : target);
    });

    elements.viewOriginalBtn.addEventListener("click", () => setImageMode(false));
    elements.viewOpenCvBtn.addEventListener("click", () => setImageMode(true));

    [
      elements.thresholdSelect,
      elements.denoiseCheckbox,
      elements.deskewCheckbox,
      elements.removeBordersCheckbox,
      elements.cropTopInput,
      elements.cropBottomInput,
    ].forEach((el) => {
      el.addEventListener("change", () => {
        if (state.docId && state.showPreprocessed) renderCurrentPageImage();
      });
    });

    elements.zoomOutBtn.addEventListener("click", () => updateZoom(state.zoomPercent - ZOOM_STEP));
    elements.zoomInBtn.addEventListener("click", () => updateZoom(state.zoomPercent + ZOOM_STEP));

    elements.modeCurrentPageBtn.addEventListener("click", () => setTextViewMode("current"));
    elements.modeAllPagesBtn.addEventListener("click", () => setTextViewMode("all"));

    elements.copyTextBtn.addEventListener("click", copyVisibleText);
    elements.extractedTextArea.addEventListener("input", handleTextEdit);

    document.addEventListener("keydown", (event) => {
      if (!state.docId) return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (event.key === "ArrowLeft") goToPage(state.currentPage - 1);
      if (event.key === "ArrowRight") goToPage(state.currentPage + 1);
    });
  }

  async function checkHealth() {
    try {
      const response = await fetch("/api/health");
      const data = await response.json();
      state.engines.tesseract = data.tesseract || state.engines.tesseract;
      state.engines.easyocr = data.easyocr || state.engines.easyocr;

      if (data.default_workers) {
        state.defaultWorkers = data.default_workers;
        const autoOpt = elements.workersSelect.querySelector('option[value="0"]');
        if (autoOpt) autoOpt.textContent = `Auto (${data.default_workers} cores)`;
      }

      syncEngineUi();
    } catch {
      elements.tesseractFooter.textContent = "Backend unreachable";
    }
  }

  function syncEngineUi() {
    const engine = elements.engineSelect.value || "tesseract";
    const info = state.engines[engine] || {};
    const isEasyOcr = engine === "easyocr";

    populateLanguages(info.languages || ["ben", "ben+eng", "eng"]);

    // Tesseract-specific controls are disabled when EasyOCR is selected
    elements.workersSelect.disabled = isEasyOcr;
    elements.psmSelect.disabled = isEasyOcr;
    elements.workersSelect.classList.toggle("opacity-50", isEasyOcr);
    elements.psmSelect.classList.toggle("opacity-50", isEasyOcr);

    hideAlert();
    if (info.available && info.has_bengali) {
      elements.tesseractFooter.textContent = isEasyOcr
        ? "EasyOCR ready — Bengali (bn) enabled"
        : "Tesseract OCR ready — Bengali (ben) enabled";
      elements.tesseractFooter.className = "text-emerald-700 font-medium";
    } else if (info.available) {
      elements.tesseractFooter.textContent = `${isEasyOcr ? "EasyOCR" : "Tesseract"} ready (Bengali missing)`;
      elements.tesseractFooter.className = "text-amber-700 font-medium";
      showAlert(info.message || "Bengali language support is missing for the selected engine.", "warning");
    } else {
      elements.tesseractFooter.textContent = `${isEasyOcr ? "EasyOCR" : "Tesseract"} not installed`;
      elements.tesseractFooter.className = "text-amber-700 font-medium";
      showAlert(info.message || "Selected OCR engine is not installed.", "warning");
    }
  }

  function populateLanguages(languages) {
    const previous = elements.langSelect.value;
    const labels = {
      ben: "ben (Bengali)",
      "ben+eng": "ben+eng (Bengali + English)",
      eng: "eng (English)",
    };
    elements.langSelect.innerHTML = "";
    languages.forEach((lang) => {
      const option = document.createElement("option");
      option.value = lang;
      option.textContent = labels[lang] || lang;
      elements.langSelect.appendChild(option);
    });
    if (languages.includes(previous)) {
      elements.langSelect.value = previous;
    } else if (languages.includes("ben")) {
      elements.langSelect.value = "ben";
    }
  }

  async function uploadPdf(file) {
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      showAlert("Please select a valid .pdf file.", "error");
      return;
    }

    hideAlert();
    closeEventStream();
    setFooterStatus(`Uploading ${file.name}...`);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("/api/documents", { method: "POST", body: formData });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Upload failed.");
      }

      loadDocumentState(payload);
      setFooterStatus(`Loaded "${payload.filename}" (${payload.page_count} page${payload.page_count === 1 ? "" : "s"}).`);
    } catch (error) {
      showAlert(error.message || "Failed to upload PDF.", "error");
      setFooterStatus("Upload failed.");
    }
  }

  function loadDocumentState(doc) {
    state.docId = doc.doc_id;
    state.filename = doc.filename;
    state.pageCount = doc.page_count;
    state.currentPage = 1;
    state.jobStatus = doc.job_status || "idle";
    state.pages.clear();

    (doc.pages || []).forEach((page) => {
      state.pages.set(page.page_number, page);
    });

    elements.bookTitleInput.value = doc.title || "";
    elements.bookAuthorInput.value = doc.author || "";
    elements.totalPagesLabel.textContent = String(state.pageCount);
    elements.pageNumberInput.max = String(state.pageCount);

    elements.uploadSection.classList.add("hidden");
    elements.workspaceSection.classList.remove("hidden");
    elements.metadataBar.classList.remove("hidden");
    elements.progressContainer.classList.add("hidden");

    updateActionButtons();
    goToPage(1);
  }

  function goToPage(pageNumber) {
    if (!state.docId) return;
    const clamped = Math.max(1, Math.min(state.pageCount, pageNumber));
    state.currentPage = clamped;

    elements.pageNumberInput.value = String(clamped);
    elements.prevPageBtn.disabled = clamped <= 1;
    elements.nextPageBtn.disabled = clamped >= state.pageCount;

    renderCurrentPageImage();
    renderTextPane();
  }

  function setImageMode(preprocessed) {
    state.showPreprocessed = preprocessed;
    elements.viewOriginalBtn.className = preprocessed
      ? "px-2 py-1 bg-white text-slate-600 hover:bg-slate-100 font-medium"
      : "px-2 py-1 bg-indigo-600 text-white font-medium";
    elements.viewOpenCvBtn.className = preprocessed
      ? "px-2 py-1 bg-indigo-600 text-white font-medium"
      : "px-2 py-1 bg-white text-slate-600 hover:bg-slate-100 font-medium";
    renderCurrentPageImage();
  }

  function renderCurrentPageImage() {
    if (!state.docId) return;
    const params = new URLSearchParams();
    if (state.showPreprocessed) {
      params.set("preprocessed", "true");
      params.set("threshold_method", elements.thresholdSelect.value);
      params.set("denoise", String(elements.denoiseCheckbox.checked));
      params.set("deskew", String(elements.deskewCheckbox.checked));
      params.set("remove_borders", String(elements.removeBordersCheckbox.checked));
      params.set("crop_top_percent", String(Number.parseFloat(elements.cropTopInput.value) || 0));
      params.set("crop_bottom_percent", String(Number.parseFloat(elements.cropBottomInput.value) || 0));
    }

    const query = params.toString();
    const url = `/api/documents/${state.docId}/pages/${state.currentPage}/image${query ? `?${query}` : ""}`;

    elements.imageLoadingSpinner.classList.remove("hidden");
    elements.pdfPageImage.onload = () => elements.imageLoadingSpinner.classList.add("hidden");
    elements.pdfPageImage.onerror = () => elements.imageLoadingSpinner.classList.add("hidden");
    elements.pdfPageImage.src = url;
  }

  function updateZoom(nextZoom) {
    state.zoomPercent = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, nextZoom));
    elements.zoomLabel.textContent = `${state.zoomPercent}%`;
    elements.pdfPageImage.style.width = `${state.zoomPercent}%`;
  }

  function setTextViewMode(mode) {
    state.textViewMode = mode;
    const isCurrent = mode === "current";
    elements.modeCurrentPageBtn.className = isCurrent
      ? "px-2 py-1 bg-indigo-600 text-white font-medium"
      : "px-2 py-1 bg-white text-slate-600 hover:bg-slate-100 font-medium";
    elements.modeAllPagesBtn.className = isCurrent
      ? "px-2 py-1 bg-white text-slate-600 hover:bg-slate-100 font-medium"
      : "px-2 py-1 bg-indigo-600 text-white font-medium";
    renderTextPane();
  }

  function renderTextPane() {
    if (!state.docId) return;
    elements.saveIndicator.classList.add("hidden");

    if (state.textViewMode === "all") {
      elements.textPaneTitle.textContent = `All Extracted Pages (${state.pageCount})`;
      elements.extractedTextArea.readOnly = true;
      const combined = [];
      for (let i = 1; i <= state.pageCount; i += 1) {
        const page = state.pages.get(i);
        if (page?.text?.trim()) {
          combined.push(`--- Page ${i} ---\n${page.text.trim()}`);
        }
      }
      elements.extractedTextArea.value = combined.join("\n\n");
      setPageBadge(combined.length > 0 ? "completed" : "pending", null);
      return;
    }

    const page = state.pages.get(state.currentPage) || {
      page_number: state.currentPage,
      status: "pending",
      text: "",
      confidence: null,
    };

    elements.textPaneTitle.textContent = `Page ${state.currentPage} Extracted Text`;
    elements.extractedTextArea.readOnly = false;
    elements.extractedTextArea.value = page.text || "";
    setPageBadge(page.status, page.confidence, page.error);
  }

  function setPageBadge(status, confidence, errorMessage) {
    const badge = elements.pageStatusBadge;
    if (status === "processing") {
      badge.textContent = "Extracting...";
      badge.className = "px-2 py-0.5 rounded-full bg-indigo-100 text-indigo-700 font-medium animate-pulse";
    } else if (status === "completed") {
      const confLabel = confidence != null ? ` • ${confidence}% conf.` : "";
      badge.textContent = `Extracted${confLabel}`;
      badge.className = "px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-700 font-medium";
    } else if (status === "failed") {
      badge.textContent = errorMessage ? `Failed: ${errorMessage}` : "Failed";
      badge.className = "px-2 py-0.5 rounded-full bg-rose-100 text-rose-700 font-medium";
    } else {
      badge.textContent = "Pending";
      badge.className = "px-2 py-0.5 rounded-full bg-slate-100 text-slate-600 font-medium";
    }
  }

  async function startConversion() {
    if (!state.docId || state.jobStatus === "running") return;
    hideAlert();

    const selectedEngine = elements.engineSelect.value || "tesseract";
    const selectedWorkers = Number.parseInt(elements.workersSelect.value, 10) || state.defaultWorkers;
    const options = {
      ocr_engine: selectedEngine,
      language: elements.langSelect.value || "ben",
      dpi: Number.parseInt(elements.dpiSelect.value, 10) || 300,
      workers: selectedWorkers,
      threshold_method: elements.thresholdSelect.value || "none",
      denoise: elements.denoiseCheckbox.checked,
      deskew: elements.deskewCheckbox.checked,
      remove_borders: elements.removeBordersCheckbox.checked,
      filter_garbage: elements.filterGarbageCheckbox.checked,
      min_confidence: Number.parseFloat(elements.minConfidenceSelect.value) || 0,
      crop_top_percent: Number.parseFloat(elements.cropTopInput.value) || 0,
      crop_bottom_percent: Number.parseFloat(elements.cropBottomInput.value) || 0,
      tesseract_psm: Number.parseInt(elements.psmSelect.value, 10) || 3,
    };

    openEventStream(state.docId);

    try {
      const response = await fetch(`/api/documents/${state.docId}/convert`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(options),
      });
      const payload = await response.json();
      if (!response.ok) {
        closeEventStream();
        throw new Error(payload.detail || "Failed to start OCR conversion.");
      }

      state.jobStatus = "running";
      state.jobStartedAtMs = Date.now();
      for (let i = 1; i <= state.pageCount; i += 1) {
        state.pages.set(i, { page_number: i, status: "pending", text: "", confidence: null, error: null });
      }
      elements.progressContainer.classList.remove("hidden");
      const startMsg =
        selectedEngine === "easyocr"
          ? "Starting EasyOCR (first run may take a moment to load Bengali model)..."
          : `Starting Tesseract parallel OCR (${payload.workers || selectedWorkers} workers)...`;
      updateProgress(0, state.pageCount, startMsg);
      updateActionButtons();
      renderTextPane();
    } catch (error) {
      showAlert(error.message || "Unable to convert PDF.", "error");
    }
  }

  async function cancelConversion() {
    if (!state.docId || state.jobStatus !== "running") return;
    elements.stopBtn.disabled = true;
    try {
      await fetch(`/api/documents/${state.docId}/cancel`, { method: "POST" });
      setFooterStatus("Stopping after active pages finish...");
    } catch {
      elements.stopBtn.disabled = false;
    }
  }

  function openEventStream(docId) {
    closeEventStream();
    const source = new EventSource(`/api/documents/${docId}/events`);
    state.eventSource = source;

    source.addEventListener("page_started", (event) => {
      const data = JSON.parse(event.data);
      const page = state.pages.get(data.page_number) || { page_number: data.page_number, text: "" };
      page.status = "processing";
      state.pages.set(data.page_number, page);
      updateProgress(
        countProcessedPages(),
        data.total_pages,
        `Extracting page ${data.page_number} of ${data.total_pages}...`
      );
      if (state.currentPage === data.page_number && state.textViewMode === "current") {
        setPageBadge("processing", null);
      }
    });

    source.addEventListener("page_completed", (event) => {
      const data = JSON.parse(event.data);
      state.pages.set(data.page_number, {
        page_number: data.page_number,
        status: "completed",
        text: data.text || "",
        confidence: data.confidence,
        error: null,
      });
      updateProgress(
        data.processed_pages,
        data.total_pages,
        formatLiveSpeedLabel(data.processed_pages, data.total_pages)
      );
      updateActionButtons();
      if (state.textViewMode === "all" || state.currentPage === data.page_number) {
        renderTextPane();
      }
    });

    source.addEventListener("page_failed", (event) => {
      const data = JSON.parse(event.data);
      state.pages.set(data.page_number, {
        page_number: data.page_number,
        status: "failed",
        text: "",
        confidence: null,
        error: data.error,
      });
      updateProgress(
        data.processed_pages,
        data.total_pages,
        `Page ${data.page_number} failed: ${data.error}`
      );
      if (state.currentPage === data.page_number && state.textViewMode === "current") {
        renderTextPane();
      }
    });

    source.addEventListener("job_completed", (event) => {
      const data = JSON.parse(event.data);
      state.jobStatus = "completed";
      closeEventStream();
      const elapsedSec = Math.max(0.1, (Date.now() - state.jobStartedAtMs) / 1000).toFixed(1);
      updateProgress(
        data.total_pages,
        data.total_pages,
        `Extraction complete (${data.total_pages} pages in ${elapsedSec}s)! Click EPUB to download.`
      );
      updateActionButtons();
      renderTextPane();
      setFooterStatus(`Extraction completed in ${elapsedSec}s. Ready to download EPUB.`);
    });

    source.addEventListener("job_cancelled", (event) => {
      const data = JSON.parse(event.data);
      state.jobStatus = "cancelled";
      closeEventStream();
      updateProgress(
        data.processed_pages,
        data.total_pages,
        `Stopped at ${data.processed_pages} of ${data.total_pages} pages.`
      );
      updateActionButtons();
      renderTextPane();
      setFooterStatus("Extraction stopped. Extracted pages can still be exported to EPUB.");
    });

    source.addEventListener("job_failed", (event) => {
      const data = JSON.parse(event.data);
      state.jobStatus = "failed";
      closeEventStream();
      updateActionButtons();
      showAlert(data.error || "OCR extraction failed.", "error");
      setFooterStatus("Extraction failed.");
    });
  }

  function closeEventStream() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
  }

  function handleTextEdit() {
    if (!state.docId || state.textViewMode !== "current") return;
    const pageNumber = state.currentPage;
    const updatedText = elements.extractedTextArea.value;

    const existing = state.pages.get(pageNumber) || { page_number: pageNumber, status: "completed", confidence: null };
    existing.text = updatedText;
    if (existing.status === "pending" && updatedText.trim()) existing.status = "completed";
    state.pages.set(pageNumber, existing);
    updateActionButtons();

    clearTimeout(state.saveTimer);
    elements.saveIndicator.classList.add("hidden");
    state.saveTimer = setTimeout(async () => {
      try {
        await fetch(`/api/documents/${state.docId}/pages/${pageNumber}/text`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: updatedText }),
        });
        elements.saveIndicator.classList.remove("hidden");
      } catch {
        // Keep local edits even if background save fails transiently
      }
    }, SAVE_DEBOUNCE_MS);
  }

  async function downloadEpub() {
    if (!state.docId || !hasAnyExtractedText()) return;
    hideAlert();

    const originalDisabled = elements.downloadEpubBtn.disabled;
    elements.downloadEpubBtn.disabled = true;
    setFooterStatus("Generating EPUB file...");

    try {
      const response = await fetch(`/api/documents/${state.docId}/epub`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: elements.bookTitleInput.value.trim() || undefined,
          author: elements.bookAuthorInput.value.trim() || undefined,
          language: elements.langSelect.value || "ben",
          include_cover: elements.coverCheckbox.checked,
          clean_text: true,
        }),
      });

      if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.detail || "Failed to generate EPUB.");
      }

      const blob = await response.blob();
      const disposition = response.headers.get("Content-Disposition") || "";
      const utf8Match = disposition.match(/filename\*=UTF-8''([^;]+)/i);
      const asciiMatch = disposition.match(/filename="([^"]+)"/i);
      const downloadName = utf8Match
        ? decodeURIComponent(utf8Match[1])
        : asciiMatch?.[1] || "book.epub";

      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = downloadName;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);

      setFooterStatus(`Downloaded ${downloadName}`);
    } catch (error) {
      showAlert(error.message || "Failed to download EPUB.", "error");
      setFooterStatus("EPUB export failed.");
    } finally {
      elements.downloadEpubBtn.disabled = originalDisabled;
      updateActionButtons();
    }
  }

  async function copyVisibleText() {
    const text = elements.extractedTextArea.value;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      const original = elements.copyTextBtn.querySelector("span").textContent;
      elements.copyTextBtn.querySelector("span").textContent = "Copied!";
      setTimeout(() => {
        elements.copyTextBtn.querySelector("span").textContent = original;
      }, 1200);
    } catch {
      // Clipboard API unavailable
    }
  }

  function formatLiveSpeedLabel(processed, total) {
    const elapsedSec = Math.max(0.1, (Date.now() - state.jobStartedAtMs) / 1000);
    const rate = processed / elapsedSec;
    const remaining = Math.max(0, total - processed);
    const etaSec = rate > 0 ? Math.ceil(remaining / rate) : 0;
    const etaText = etaSec > 0 ? ` • ~${etaSec}s left` : "";
    return `Extracted ${processed} of ${total} pages (${rate.toFixed(1)} pages/sec${etaText})`;
  }

  function updateActionButtons() {
    const isRunning = state.jobStatus === "running";
    elements.convertBtn.disabled = !state.docId || isRunning;
    elements.convertBtnLabel.textContent = isRunning ? "Extracting..." : "Convert";
    elements.stopBtn.classList.toggle("hidden", !isRunning);
    elements.stopBtn.disabled = !isRunning;
    elements.downloadEpubBtn.disabled = !state.docId || !hasAnyExtractedText();
  }

  function hasAnyExtractedText() {
    for (const page of state.pages.values()) {
      if (page?.text?.trim()) return true;
    }
    return false;
  }

  function countProcessedPages() {
    let count = 0;
    for (const page of state.pages.values()) {
      if (page.status === "completed" || page.status === "failed") count += 1;
    }
    return count;
  }

  function updateProgress(processed, total, label) {
    const percent = total > 0 ? Math.round((processed / total) * 100) : 0;
    elements.progressText.textContent = label;
    elements.progressPercent.textContent = `${percent}%`;
    elements.progressBar.style.width = `${percent}%`;
  }

  function showAlert(message, type = "warning") {
    elements.alertBanner.textContent = message;
    elements.alertBanner.classList.remove("hidden");
    elements.alertBanner.className =
      type === "error"
        ? "px-4 py-2 text-sm border-b bg-rose-50 border-rose-200 text-rose-800"
        : "px-4 py-2 text-sm border-b bg-amber-50 border-amber-200 text-amber-900";
  }

  function hideAlert() {
    elements.alertBanner.classList.add("hidden");
  }

  function setFooterStatus(text) {
    elements.footerStatus.textContent = text;
  }
})();
