"""SQLite database for persistent invoice history."""

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .models import InvoiceData


DATABASE_PATH = (
    Path(__file__).resolve().parents[2]
    / "invoice_history.db"
)


@dataclass(frozen=True)
class InvoiceHistoryRecord:
    """Previously processed invoice information."""

    id: int
    source_filename: str
    invoice: InvoiceData
    verification_status: str
    payment_status: str
    created_at: str


def _normalize_identifier(value: str | None) -> str | None:
    """Normalize identifiers for reliable comparisons."""

    if not value:
        return None

    normalized = "".join(
        character.casefold()
        for character in value
        if character.isalnum()
    )

    return normalized or None


def _get_supplier_identity(
    supplier_tax_id: str | None,
    supplier_name: str | None,
) -> str | None:
    """Prefer supplier tax ID, otherwise use supplier name."""

    tax_id = _normalize_identifier(supplier_tax_id)
    name = _normalize_identifier(supplier_name)

    if tax_id:
        return f"tax:{tax_id}"

    if name:
        return f"name:{name}"

    return None


def initialize_database() -> None:
    """Create the invoice history table if it does not exist."""

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS invoice_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                supplier_identity TEXT NOT NULL,
                invoice_number TEXT NOT NULL,
                source_filename TEXT NOT NULL,
                invoice_json TEXT NOT NULL,
                verification_status TEXT NOT NULL,
                payment_status TEXT NOT NULL DEFAULT 'unpaid',
                created_at TEXT NOT NULL
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_invoice_identity
            ON invoice_history (
                supplier_identity,
                invoice_number
            )
            """
        )


def _row_to_record(row: sqlite3.Row) -> InvoiceHistoryRecord:
    """Convert a database row into an invoice history record."""

    return InvoiceHistoryRecord(
        id=row["id"],
        source_filename=row["source_filename"],
        invoice=InvoiceData.model_validate_json(
            row["invoice_json"]
        ),
        verification_status=row["verification_status"],
        payment_status=row["payment_status"],
        created_at=row["created_at"],
    )


def find_previous_invoice(
    invoice: InvoiceData,
) -> InvoiceHistoryRecord | None:
    """Find the most recently stored matching invoice."""

    supplier_identity = _get_supplier_identity(
        invoice.supplier_tax_id,
        invoice.supplier_name,
    )

    invoice_number = _normalize_identifier(
        invoice.invoice_number
    )

    if not supplier_identity or not invoice_number:
        return None

    initialize_database()

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row

        row = connection.execute(
            """
            SELECT *
            FROM invoice_history
            WHERE supplier_identity = ?
              AND invoice_number = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (
                supplier_identity,
                invoice_number,
            ),
        ).fetchone()

    if row is None:
        return None

    return _row_to_record(row)


def get_invoice_history() -> list[InvoiceHistoryRecord]:
    """Retrieve all previously saved invoices for analysis."""

    initialize_database()

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute(
            """
            SELECT *
            FROM invoice_history
            ORDER BY id ASC
            """
        ).fetchall()

    return [
        _row_to_record(row)
        for row in rows
    ]


def save_invoice_history(
    source_filename: str,
    invoice: InvoiceData,
    *,
    verification_status: str = "verified",
    payment_status: str = "unpaid",
) -> int:
    """Save a reviewed invoice without deleting earlier records."""

    supplier_identity = _get_supplier_identity(
        invoice.supplier_tax_id,
        invoice.supplier_name,
    )

    invoice_number = _normalize_identifier(
        invoice.invoice_number
    )

    if not supplier_identity or not invoice_number:
        raise ValueError(
            "Supplier identity and invoice number are required "
            "to save invoice history."
        )

    allowed_verification_statuses = {
        "verified",
        "review",
        "rejected",
    }

    allowed_payment_statuses = {
        "unpaid",
        "paid",
        "processing",
    }

    if verification_status not in allowed_verification_statuses:
        raise ValueError("Invalid verification status.")

    if payment_status not in allowed_payment_statuses:
        raise ValueError("Invalid payment status.")

    initialize_database()

    created_at = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(DATABASE_PATH) as connection:
        cursor = connection.execute(
            """
            INSERT INTO invoice_history (
                supplier_identity,
                invoice_number,
                source_filename,
                invoice_json,
                verification_status,
                payment_status,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                supplier_identity,
                invoice_number,
                source_filename,
                invoice.model_dump_json(),
                verification_status,
                payment_status,
                created_at,
            ),
        )

        return int(cursor.lastrowid)