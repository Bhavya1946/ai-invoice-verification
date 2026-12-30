
"""Common text extraction for PDF and image documents."""

from pathlib import Path

from .pdf_extractor import (
    PDFExtractionError,
    extract_text_from_pdf_with_method,
)
from .ocr_extractor import (
    OCRExtractionError,
    extract_text_from_image_with_ocr,
)


class DocumentExtractionError(ValueError):
    """Raised when document text extraction fails."""


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".jpg",
    ".jpeg",
    ".png",
}


def extract_document_text(
    file_bytes: bytes,
    filename: str,
) -> tuple[str, str]:
    """Extract text from PDF, JPG, JPEG or PNG files."""

    if not file_bytes:
        raise DocumentExtractionError(
            "The uploaded document is empty."
        )

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentExtractionError(
            f"Unsupported file format: {extension}. "
            "Supported formats: PDF, JPG, JPEG and PNG."
        )

    try:
        if extension == ".pdf":
            return extract_text_from_pdf_with_method(file_bytes)

        text = extract_text_from_image_with_ocr(file_bytes)
        return text, "ocr"

    except (PDFExtractionError, OCRExtractionError) as exc:
        raise DocumentExtractionError(
            f"Could not extract text from {filename}: {exc}"
        ) from exc
