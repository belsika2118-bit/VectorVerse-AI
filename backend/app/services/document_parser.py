"""Turn an uploaded file into clean text. Only text is kept: files are never saved."""

import io
import re
from pathlib import PurePath

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_TEXT_CHARS = 500_000
MAX_PDF_PAGES = 200
ALLOWED_EXTENSIONS = (".txt", ".md", ".pdf")

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class DocumentError(Exception):
    """The file cannot be used. The message is safe to show to the user."""


def safe_filename(name: str) -> str:
    """Keep only the file name: no folders, no control characters."""
    base = PurePath((name or "").replace("\\", "/")).name
    base = _CONTROL.sub("", base).strip()
    return (base or "upload")[:255]


def extension_of(filename: str) -> str:
    return PurePath(filename).suffix.lower()


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentError("PDF support needs: pip install pypdf (in the backend venv).") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise DocumentError("Encrypted PDFs are not supported.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise DocumentError(f"PDFs can have at most {MAX_PDF_PAGES} pages here.")
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError("Could not read this PDF. Is it a valid, text-based PDF?") from exc


def extract_text(filename: str, data: bytes) -> str:
    extension = extension_of(filename)
    if extension not in ALLOWED_EXTENSIONS:
        raise DocumentError("Only .txt, .md and .pdf files are supported.")
    if extension == ".pdf":
        raw = _read_pdf(data)
    else:
        try:
            raw = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentError("Text files must be saved as UTF-8.") from exc
    text = normalize_text(raw)
    if not text:
        raise DocumentError(
            "No text could be extracted. Scanned PDFs (images) are not supported: no OCR."
        )
    if len(text) > MAX_TEXT_CHARS:
        raise DocumentError(f"The text is longer than {MAX_TEXT_CHARS:,} characters.")
    return text