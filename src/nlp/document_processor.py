"""PDF and text safety manual ingestion, cleaning, and metadata-preserving chunking."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pymupdf
import requests
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import AppSettings, load_settings
from src.utils.exceptions import DocumentIngestionError
from src.utils.logger import get_logger

logger = get_logger("safety_copilot.document_processor")

PUBLIC_SAFETY_MANUALS: dict[str, dict[str, str]] = {
    "osha3151_personal_protective_equipment.pdf": {
        "title": "OSHA 3151 - Personal Protective Equipment",
        "url": "https://www.osha.gov/sites/default/files/publications/osha3151.pdf",
        "license": "U.S. Government Public Domain (OSHA)",
    },
    "osha2202_construction_industry_digest.pdf": {
        "title": "OSHA 2202 - Construction Industry Digest",
        "url": "https://www.osha.gov/sites/default/files/publications/osha2202.pdf",
        "license": "U.S. Government Public Domain (OSHA)",
    },
}

SUPPORTED_DOC_EXTENSIONS = {".pdf", ".txt", ".md"}


def download_public_manuals(manuals_dir: Path, force: bool = False) -> list[Path]:
    """Download public-domain OSHA safety PDFs into the manuals directory."""
    manuals_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
        )
    }

    for filename, meta in PUBLIC_SAFETY_MANUALS.items():
        dest = manuals_dir / filename
        if dest.exists() and dest.stat().st_size > 10_000 and not force:
            logger.info("Safety manual already present: %s", dest.name)
            downloaded.append(dest)
            continue

        logger.info("Downloading public-domain manual %s from %s", filename, meta["url"])
        try:
            with requests.get(meta["url"], headers=headers, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                content_type = resp.headers.get("content-type", "").lower()
                data = resp.content
                if "pdf" not in content_type and not data.startswith(b"%PDF"):
                    raise DocumentIngestionError(
                        f"Expected PDF bytes from {meta['url']}, got content-type={content_type!r}"
                    )
                dest.write_bytes(data)
            downloaded.append(dest)
            logger.info("Saved %s (%.1f KB)", dest.name, dest.stat().st_size / 1024.0)
        except Exception as exc:
            logger.warning("Could not download %s automatically: %s", filename, exc)

    return downloaded


def clean_extracted_text(raw_text: str) -> str:
    """Normalize PDF/text noise while keeping paragraph boundaries intact."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words broken across line-end hyphens (e.g. "protec-\ntion")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    # Remove isolated page number lines or common OSHA running footer artifacts
    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            cleaned_lines.append("")
            continue
        if re.fullmatch(r"(page\s*)?\d{1,4}(\s*of\s*\d{1,4})?", stripped, flags=re.IGNORECASE):
            continue
        cleaned_lines.append(re.sub(r"[ \t]+", " ", stripped))

    text = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive newlines into double newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _infer_document_title(file_path: Path, pdf_metadata: dict[str, Any] | None = None) -> str:
    """Derive a clean human-readable document title from catalog, PDF metadata, or filename."""
    if file_path.name in PUBLIC_SAFETY_MANUALS:
        return PUBLIC_SAFETY_MANUALS[file_path.name]["title"]
    if pdf_metadata:
        raw_title = str(pdf_metadata.get("title") or "").strip()
        if raw_title and len(raw_title) > 3 and not raw_title.lower().startswith("microsoft"):
            return raw_title
    return file_path.stem.replace("_", " ").replace("-", " ").title()


def extract_pages_from_pdf(pdf_path: Path) -> tuple[str, list[tuple[int, str]]]:
    """Extract cleaned text page-by-page from a PDF using PyMuPDF with pypdf fallback."""
    if not pdf_path.exists():
        raise DocumentIngestionError(f"PDF file not found: {pdf_path}")

    pages: list[tuple[int, str]] = []
    title = _infer_document_title(pdf_path)

    try:
        with pymupdf.open(pdf_path) as doc:
            title = _infer_document_title(pdf_path, doc.metadata)
            for idx, page in enumerate(doc, start=1):
                cleaned = clean_extracted_text(page.get_text("text") or "")
                if cleaned:
                    pages.append((idx, cleaned))
        if pages:
            return title, pages
    except Exception as exc:
        logger.warning("PyMuPDF failed on %s (%s); trying pypdf fallback.", pdf_path.name, exc)

    try:
        reader = PdfReader(str(pdf_path))
        meta = reader.metadata or {}
        title = _infer_document_title(pdf_path, {"title": getattr(meta, "title", "")})
        for idx, page in enumerate(reader.pages, start=1):
            cleaned = clean_extracted_text(page.extract_text() or "")
            if cleaned:
                pages.append((idx, cleaned))
    except Exception as exc:
        raise DocumentIngestionError(f"Failed to parse PDF {pdf_path}: {exc}") from exc

    if not pages:
        raise DocumentIngestionError(f"No extractable text found in PDF: {pdf_path}")
    return title, pages


def extract_pages_from_text(text_path: Path) -> tuple[str, list[tuple[int, str]]]:
    """Read a plain-text or markdown safety manual into page-indexed sections."""
    if not text_path.exists():
        raise DocumentIngestionError(f"Text manual not found: {text_path}")
    raw = text_path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_extracted_text(raw)
    if not cleaned:
        raise DocumentIngestionError(f"Empty text document: {text_path}")
    title = _infer_document_title(text_path)
    return title, [(1, cleaned)]


class SafetyDocumentProcessor:
    """Clean, split, and attach citation metadata to safety manuals."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        min_chunk_chars: int | None = None,
        settings: AppSettings | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.chunk_size = chunk_size or self.settings.nlp.chunk_size
        self.chunk_overlap = chunk_overlap or self.settings.nlp.chunk_overlap
        self.min_chunk_chars = (
            self.settings.nlp.min_chunk_chars if min_chunk_chars is None else min_chunk_chars
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", "; ", " ", ""],
            add_start_index=True,
        )

    def process_file(self, file_path: Path | str) -> list[Document]:
        """Extract pages from a single PDF/TXT/MD file and return citation-tagged Documents."""
        path = Path(file_path)
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_DOC_EXTENSIONS:
            raise DocumentIngestionError(
                f"Unsupported document extension {suffix!r} for {path}. "
                f"Supported: {sorted(SUPPORTED_DOC_EXTENSIONS)}"
            )

        if suffix == ".pdf":
            doc_title, pages = extract_pages_from_pdf(path)
        else:
            doc_title, pages = extract_pages_from_text(path)

        chunks: list[Document] = []
        global_chunk_idx = 0
        for page_num, page_text in pages:
            page_doc = Document(
                page_content=page_text,
                metadata={
                    "source_file": path.name,
                    "source_path": str(path),
                    "document_title": doc_title,
                    "page_number": page_num,
                },
            )
            split_docs = self.splitter.split_documents([page_doc])
            for sd in split_docs:
                content = sd.page_content.strip()
                if len(content) < self.min_chunk_chars:
                    continue
                start_idx = int(sd.metadata.get("start_index", 0))
                chunk_id = f"{path.stem}_p{page_num}_c{global_chunk_idx}"
                sd.page_content = content
                sd.metadata.update(
                    {
                        "chunk_id": chunk_id,
                        "chunk_index": global_chunk_idx,
                        "char_start": start_idx,
                        "char_end": start_idx + len(content),
                    }
                )
                chunks.append(sd)
                global_chunk_idx += 1

        logger.info("Processed %s -> %d chunks (%d pages)", path.name, len(chunks), len(pages))
        return chunks

    def process_directory(self, directory: Path | str) -> list[Document]:
        """Process all supported safety manuals inside a directory."""
        root = Path(directory)
        if not root.exists():
            raise DocumentIngestionError(f"Manuals directory does not exist: {root}")
        files = sorted(
            p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_DOC_EXTENSIONS
        )
        if not files:
            raise DocumentIngestionError(f"No PDF/TXT/MD manuals found in {root}")

        all_chunks: list[Document] = []
        for f in files:
            all_chunks.extend(self.process_file(f))
        return all_chunks
