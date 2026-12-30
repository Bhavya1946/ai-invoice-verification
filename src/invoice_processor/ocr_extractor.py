
"""Local OCR extraction for scanned PDFs and image documents."""

import os
from io import BytesIO
from pathlib import Path

import pymupdf
from PIL import Image


class OCRExtractionError(ValueError):
    """Raised when local OCR cannot extract usable text."""


def _find_tessdata() -> Path:
    """Find the folder containing Tesseract language files."""

    possible_locations = [
        os.getenv("TESSDATA_PREFIX"),
        r"C:\Program Files\Tesseract-OCR\tessdata",
    ]

    for location in possible_locations:
        if location:
            path = Path(location)
            if path.is_dir():
                return path

    raise OCRExtractionError(
        "Tesseract language data was not found. "
        "Expected it in C:\\Program Files\\Tesseract-OCR\\tessdata."
    )


def _run_ocr(
    document_bytes: bytes,
    filetype: str,
    *,
    languages: str = "eng",
    dpi: int = 300,
    tessdata_path: str | Path | None = None,
) -> str:
    """Run OCR on a PDF or image document."""

    if not document_bytes:
        raise OCRExtractionError("The uploaded document is empty.")

    tessdata = Path(tessdata_path) if tessdata_path else _find_tessdata()

    if not tessdata.is_dir():
        raise OCRExtractionError(
            f"Tesseract language data was not found at: {tessdata}"
        )

    extracted_pages: list[str] = []

    try:
        with pymupdf.open(
            stream=document_bytes,
            filetype=filetype,
        ) as document:

            if document.page_count == 0:
                raise OCRExtractionError(
                    "The document contains no pages."
                )

            for page_number, page in enumerate(document, start=1):
                text_page = page.get_textpage_ocr(
                    language=languages,
                    dpi=dpi,
                    full=True,
                    tessdata=str(tessdata),
                )

                page_text = page.get_text(
                    "text",
                    textpage=text_page,
                ).strip()

                if page_text:
                    extracted_pages.append(
                        f"--- Page {page_number} ---\n{page_text}"
                    )

    except OCRExtractionError:
        raise
    except Exception as exc:
        raise OCRExtractionError(
            f"Local OCR failed: {exc}"
        ) from exc

    combined_text = "\n\n".join(extracted_pages).strip()

    if not combined_text:
        raise OCRExtractionError(
            "Local OCR finished, but no readable text was found."
        )

    return combined_text


def extract_text_with_ocr(
    pdf_bytes: bytes,
    *,
    languages: str = "eng",
    dpi: int = 300,
    tessdata_path: str | Path | None = None,
) -> str:
    """Extract text from every scanned PDF page using OCR."""

    return _run_ocr(
        pdf_bytes,
        "pdf",
        languages=languages,
        dpi=dpi,
        tessdata_path=tessdata_path,
    )


def extract_text_from_image_with_ocr(
    image_bytes: bytes,
    *,
   languages: str = "eng",
    dpi: int = 300,
    tessdata_path: str | Path | None = None,
) -> str:
    """Extract text from JPG, JPEG or PNG images using OCR."""

    if not image_bytes:
        raise OCRExtractionError("The uploaded image is empty.")

    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.load()

            # Convert the image into a consistent PNG format.
            image = image.convert("RGB")

            image_buffer = BytesIO()
            image.save(image_buffer, format="PNG")
            png_bytes = image_buffer.getvalue()

    except Exception as exc:
        raise OCRExtractionError(
            f"The uploaded image could not be read: {exc}"
        ) from exc

    return _run_ocr(
        png_bytes,
        "png",
        languages=languages,
        dpi=dpi,
        tessdata_path=tessdata_path,
    )
