"""Framework-independent invoice processing workflow."""

from collections.abc import Callable
from time import perf_counter

from .models import (
    AIExtractionResult,
    ExtractedInvoice,
    InvoiceData,
    ProcessedInvoice,
    ProcessingMetrics,
    PurchaseOrderData,
    GRNData,
)
from .document_extractor import extract_document_text
from .pdf_extractor import extract_text_from_pdf_with_method


AIExtractor = Callable[
    [str],
    InvoiceData | AIExtractionResult,
]
PurchaseOrderAIExtractor = Callable[
    [str],
    PurchaseOrderData,
]
GRNAIExtractor = Callable[
    [str],
    GRNData,
]


def extract_invoice_text(
    file_bytes: bytes,
    filename: str,
) -> ExtractedInvoice:
    """Extract text from PDF or image invoices."""

    started_at = perf_counter()

    if filename.lower().endswith(".pdf"):
        text, extraction_method = extract_text_from_pdf_with_method(
            file_bytes
        )
    else:
        text, extraction_method = extract_document_text(
            file_bytes,
            filename,
        )

    extraction_seconds = perf_counter() - started_at

    return ExtractedInvoice(
        source_filename=filename,
        text=text,
        extraction_method=extraction_method,
        local_extraction_seconds=round(extraction_seconds, 4),
    )


def process_extracted_invoice(
    extracted: ExtractedInvoice,
    ai_extractor: AIExtractor,
) -> ProcessedInvoice:
    """Process previewed text and retain timing and usage metadata."""

    ai_result = ai_extractor(extracted.text)

    if isinstance(ai_result, AIExtractionResult):
        invoice = ai_result.invoice
        metrics = ai_result.metrics.model_copy(
            update={
                "extraction_method": extracted.extraction_method,
                "local_extraction_seconds": (
                    extracted.local_extraction_seconds
                ),
            }
        )
    else:
        invoice = ai_result
        metrics = ProcessingMetrics(
            extraction_method=extracted.extraction_method,
            local_extraction_seconds=extracted.local_extraction_seconds,
        )

    return ProcessedInvoice(
        source_filename=extracted.source_filename,
        invoice=invoice,
        source_text=extracted.text,
        processing_metrics=metrics,
    )


def process_invoice(
    file_bytes: bytes,
    filename: str,
    ai_extractor: AIExtractor,
) -> ProcessedInvoice:
    """Process a PDF or image invoice using AI extraction."""

    extracted = extract_invoice_text(file_bytes, filename)

    return process_extracted_invoice(
        extracted,
        ai_extractor,
    )


def process_purchase_order(
    file_bytes: bytes,
    filename: str,
    ai_extractor: PurchaseOrderAIExtractor,
) -> PurchaseOrderData:
    """Extract and process a purchase order using AI."""

    po_text, _ = extract_document_text(
        file_bytes,
        filename,
    )

    if not po_text.strip():
        raise ValueError(
            "No readable text found in the purchase order."
        )

    return ai_extractor(po_text)


def process_grn(
    file_bytes: bytes,
    filename: str,
    ai_extractor: GRNAIExtractor,
) -> GRNData:
    """Extract and process a goods receipt note using AI."""

    grn_text, _ = extract_document_text(
        file_bytes,
        filename,
    )

    if not grn_text.strip():
        raise ValueError(
            "No readable text found in the GRN."
        )

    return ai_extractor(grn_text)
