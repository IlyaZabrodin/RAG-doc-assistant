"""File loaders: turn PDF/TXT/MD files into Document objects.

Design note: a PDF is loaded page-by-page (one Document per page) so that
the final answer can cite an exact page. Plain-text files become a single
Document with ``page=None``.
"""

import logging
import uuid
from pathlib import Path

from pypdf import PdfReader

from ragdoc.schemas import Document

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def _new_doc_id() -> str:
    return uuid.uuid4().hex


def _load_pdf(path: Path) -> list[Document]:
    reader = PdfReader(str(path))
    doc_id = _new_doc_id()
    docs: list[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            # Scanned/image-only pages produce no text; skip them explicitly
            # instead of indexing empty chunks.
            logger.warning("Empty text on page %d of %s (scanned page?)", page_num, path.name)
            continue
        docs.append(Document(doc_id=doc_id, source=path.name, text=text, page=page_num))
    return docs


def _load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [Document(doc_id=_new_doc_id(), source=path.name, text=text)]


def load_file(path: Path) -> list[Document]:
    """Load a single file into Documents.

    Raises:
        ValueError: if the file extension is not supported.
    """
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path)
    if ext in {".txt", ".md"}:
        return _load_text(path)
    raise ValueError(f"Unsupported file type: {ext!r} ({path.name}). "
                     f"Supported: {sorted(SUPPORTED_EXTENSIONS)}")


def load_path(path: Path) -> list[Document]:
    """Load a file or every supported file in a directory (recursively)."""
    if path.is_file():
        return load_file(path)
    docs: list[Document] = []
    for file in sorted(path.rglob("*")):
        if file.is_file() and file.suffix.lower() in SUPPORTED_EXTENSIONS:
            docs.extend(load_file(file))
    return docs
