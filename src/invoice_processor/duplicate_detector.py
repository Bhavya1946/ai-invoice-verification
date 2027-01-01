
"""Exact and semantic duplicate-invoice detection."""

from dataclasses import dataclass
from functools import lru_cache

from sentence_transformers import SentenceTransformer
from .models import ProcessedInvoice


@dataclass(frozen=True)
class DuplicateInvoice:
    """A duplicate invoice and the earlier invoice it matches."""

    duplicate_index: int
    original_index: int
    duplicate_filename: str
    original_filename: str


@dataclass(frozen=True)
class SemanticDuplicate:
    """A possible semantic duplicate."""

    duplicate_index: int
    original_index: int
    duplicate_filename: str
    original_filename: str
    similarity: float


def _normalize_identifier(value: str | None) -> str | None:
    if not value:
        return None

    normalized = "".join(
        character.casefold()
        for character in value
        if character.isalnum()
    )
    return normalized or None


def _invoice_identity(
    result: ProcessedInvoice,
) -> tuple[str, str] | None:
    invoice = result.invoice
    invoice_number = _normalize_identifier(invoice.invoice_number)

    supplier_tax_id = _normalize_identifier(invoice.supplier_tax_id)
    supplier_name = _normalize_identifier(invoice.supplier_name)

    if invoice_number is None:
        return None

    if supplier_tax_id:
        supplier_identity = f"tax:{supplier_tax_id}"
    elif supplier_name:
        supplier_identity = f"name:{supplier_name}"
    else:
        return None

    return supplier_identity, invoice_number


def find_duplicate_invoices(
    results: list[ProcessedInvoice],
) -> list[DuplicateInvoice]:
    """Find exact duplicates using supplier and invoice number."""

    first_seen = {}
    duplicates = []

    for index, result in enumerate(results):
        identity = _invoice_identity(result)

        if identity is None:
            continue

        original_index = first_seen.get(identity)

        if original_index is None:
            first_seen[identity] = index
            continue

        original = results[original_index]

        duplicates.append(
            DuplicateInvoice(
                duplicate_index=index,
                original_index=original_index,
                duplicate_filename=result.source_filename,
                original_filename=original.source_filename,
            )
        )

    return duplicates


@lru_cache(maxsize=1)
def _get_model():
    """Load the embedding model once."""
    return SentenceTransformer("all-MiniLM-L6-v2")


def _invoice_text(result: ProcessedInvoice) -> str:
    invoice = result.invoice

    descriptions = " ".join(
        item.description for item in invoice.line_items
    )

    return " ".join(
        str(value)
        for value in [
            invoice.supplier_name or "",
            invoice.total_amount or "",
            invoice.currency or "",
            invoice.products_services_summary or "",
            descriptions,
        ]
        if value
    )


def find_semantic_duplicates(
    results: list[ProcessedInvoice],
    threshold: float = 0.90,
) -> list[SemanticDuplicate]:
    """Find possible duplicates using semantic similarity."""

    if len(results) < 2:
        return []

    texts = [_invoice_text(result) for result in results]

    if any(not text.strip() for text in texts):
        return []

    model = _get_model()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
    )

    exact_pairs = {
        (item.duplicate_index, item.original_index)
        for item in find_duplicate_invoices(results)
    }

    duplicates = []

    for i in range(len(results)):
        for j in range(i):
            similarity = float(embeddings[i] @ embeddings[j])

            if similarity >= threshold and (i, j) not in exact_pairs:
                duplicates.append(
                    SemanticDuplicate(
                        duplicate_index=i,
                        original_index=j,
                        duplicate_filename=results[i].source_filename,
                        original_filename=results[j].source_filename,
                        similarity=round(similarity, 4),
                    )
                )

    return duplicates
