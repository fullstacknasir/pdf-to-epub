"""EPUB3 e-book generator using EbookLib."""

from __future__ import annotations

import html
import io
import uuid
from typing import List, Optional

from ebooklib import epub

from pdf_to_epub.config import DEFAULT_AUTHOR, DEFAULT_LANGUAGE, DEFAULT_TITLE
from pdf_to_epub.text_processor import Chapter

LANGUAGE_ISO_MAP = {
    "eng": "en",
    "ben": "bn",
    "ara": "ar",
    "fra": "fr",
    "deu": "de",
    "spa": "es",
    "ita": "it",
    "por": "pt",
    "rus": "ru",
    "hin": "hi",
    "jpn": "ja",
    "kor": "ko",
    "chi_sim": "zh",
    "chi_tra": "zh",
}

DEFAULT_EPUB_CSS = """
body {
    font-family: "Noto Serif Bengali", "SolaimanLipi", "Kalpurush", "Bangla MN", "Kohinoor Bangla", "Nirmala UI", "Shonar Bangla", Georgia, "Times New Roman", serif;
    line-height: 1.85;
    margin: 5%;
    color: #1f2937;
}
section.chapter {
    margin-bottom: 2em;
}
.chapter-title {
    font-family: "Noto Sans Bengali", "Kohinoor Bangla", "Bangla Sangam MN", "Nirmala UI", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 1.5em;
    font-weight: 700;
    line-height: 1.45;
    margin: 0 0 1em 0;
    padding-bottom: 0.4em;
    border-bottom: 1px solid #d1d5db;
    page-break-after: avoid;
}
p {
    margin: 0 0 1em 0;
    text-align: justify;
    text-indent: 0;
}
""".strip()


def build_epub_bytes(
    chapters: List[Chapter],
    title: str = DEFAULT_TITLE,
    author: str = DEFAULT_AUTHOR,
    language: str = DEFAULT_LANGUAGE,
    cover_jpeg: Optional[bytes] = None,
) -> bytes:
    """Compile structured chapters and metadata into a standards-compliant EPUB archive."""
    book = epub.EpubBook()
    iso_lang = _normalize_language_code(language)

    book.set_identifier(f"urn:uuid:{uuid.uuid4()}")
    book.set_title(title.strip() or DEFAULT_TITLE)
    book.set_language(iso_lang)
    book.add_author(author.strip() or DEFAULT_AUTHOR)

    if cover_jpeg:
        book.set_cover("cover.jpg", cover_jpeg)

    stylesheet = epub.EpubItem(
        uid="style_main",
        file_name="style/main.css",
        media_type="text/css",
        content=DEFAULT_EPUB_CSS.encode("utf-8"),
    )
    book.add_item(stylesheet)

    chapter_items: List[epub.EpubHtml] = []
    for index, chapter in enumerate(chapters, start=1):
        item = _create_chapter_item(index, chapter, iso_lang, stylesheet)
        book.add_item(item)
        chapter_items.append(item)

    book.toc = tuple(chapter_items)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())

    spine: List[object] = ["nav"]
    spine.extend(chapter_items)
    book.spine = spine

    buffer = io.BytesIO()
    epub.write_epub(buffer, book, {})
    return buffer.getvalue()


def _create_chapter_item(
    index: int,
    chapter: Chapter,
    iso_lang: str,
    stylesheet: epub.EpubItem,
) -> epub.EpubHtml:
    """Create a single XHTML chapter item linked to the shared stylesheet."""
    file_name = f"chapter_{index:03d}.xhtml"
    escaped_title = html.escape(chapter.title)
    paragraphs_html = "\n".join(
        _format_paragraph_html(paragraph) for paragraph in chapter.paragraphs if paragraph.strip()
    )
    body_html = (
        f'<section class="chapter">'
        f'<div class="chapter-title">{escaped_title}</div>'
        f"{paragraphs_html}"
        f"</section>"
    )

    item = epub.EpubHtml(
        title=chapter.title,
        file_name=file_name,
        lang=iso_lang,
    )
    item.set_content(body_html.encode("utf-8"))
    item.add_item(stylesheet)
    return item


def _format_paragraph_html(paragraph: str) -> str:
    """Escape paragraph text safely while preserving intentional line breaks."""
    escaped = html.escape(paragraph).replace("\n", "<br/>")
    return f"<p>{escaped}</p>"


def _normalize_language_code(language: str) -> str:
    """Map Tesseract language codes (e.g. 'eng' or 'eng+ben') to ISO 639-1 codes."""
    primary = language.split("+")[0].strip().lower()
    if primary in LANGUAGE_ISO_MAP:
        return LANGUAGE_ISO_MAP[primary]
    return primary[:2] if len(primary) >= 2 else "en"
