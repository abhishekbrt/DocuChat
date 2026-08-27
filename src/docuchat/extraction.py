"""PDF validation and page-aware text extraction."""

from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from docuchat.domain import PageText


class DocumentExtractionError(ValueError):
    """Raised when an uploaded file cannot be read as a useful PDF."""


def extract_pdf_pages(content: bytes) -> list[PageText]:
    """Extract non-empty pages while preserving their one-indexed page numbers.

    Scanned PDFs need OCR and are intentionally rejected instead of silently
    creating an empty search index.
    """

    if not content.startswith(b"%PDF"):
        raise DocumentExtractionError("The uploaded file is not a PDF.")

    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # pypdf exposes backend-specific errors here.
                raise DocumentExtractionError("Encrypted PDFs are not supported.") from exc

        pages = [
            PageText(page_number=number, text=_clean_text(page.extract_text() or ""))
            for number, page in enumerate(reader.pages, start=1)
        ]
    except (PdfReadError, OSError, ValueError) as exc:
        raise DocumentExtractionError("The PDF could not be read.") from exc

    pages = [page for page in pages if page.text]
    if not pages:
        raise DocumentExtractionError(
            "No selectable text was found. Run OCR on scanned PDFs before uploading."
        )
    return pages


def _clean_text(text: str) -> str:
    """Collapse PDF layout whitespace into text suitable for retrieval."""

    return " ".join(text.replace("\x00", " ").split())

