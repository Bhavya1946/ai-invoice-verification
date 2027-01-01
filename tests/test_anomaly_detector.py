"""Tests for Isolation Forest invoice anomaly detection."""

import pytest

from invoice_processor.anomaly_detector import (
    MINIMUM_HISTORY_SIZE,
    detect_invoice_anomaly,
)
from invoice_processor.database import InvoiceHistoryRecord
from invoice_processor.models import InvoiceData


def make_invoice(total_amount: float | None) -> InvoiceData:
    """Create a sample invoice for testing."""

    return InvoiceData(
        supplier_name="ABC Supplies",
        invoice_number="INV-001",
        currency="INR",
        total_amount=total_amount,
        net_amount=total_amount * 0.9 if total_amount is not None else None,
        tax_amount=total_amount * 0.1 if total_amount is not None else None,
    )


def make_history(count: int) -> list[InvoiceHistoryRecord]:
    """Create historical invoices with ordinary amounts."""

    history = []

    for index in range(count):
        invoice = make_invoice(1000 + index * 10)

        history.append(
            InvoiceHistoryRecord(
                id=index + 1,
                source_filename=f"invoice_{index + 1}.pdf",
                invoice=invoice,
                verification_status="verified",
                payment_status="paid",
                created_at="2026-01-01T00:00:00+00:00",
            )
        )

    return history


def test_returns_insufficient_history_when_records_are_few():
    history = make_history(MINIMUM_HISTORY_SIZE - 1)

    result = detect_invoice_anomaly(
        make_invoice(1050),
        history=history,
    )

    assert result.status == "insufficient_history"
    assert result.is_anomaly is None
    assert result.anomaly_score is None


def test_detects_normal_invoice():
    history = make_history(30)

    result = detect_invoice_anomaly(
        make_invoice(1150),
        history=history,
    )

    assert result.status == "normal"
    assert result.is_anomaly is False
    assert result.anomaly_score is not None


def test_detects_unusual_invoice():
    history = make_history(30)

    result = detect_invoice_anomaly(
        make_invoice(1_000_000),
        history=history,
    )

    assert result.status == "anomaly"
    assert result.is_anomaly is True
    assert result.anomaly_score is not None


def test_rejects_invalid_contamination():
    history = make_history(10)

    with pytest.raises(ValueError):
        detect_invoice_anomaly(
            make_invoice(1050),
            history=history,
            contamination=0,
        )


def test_rejects_contamination_above_half():
    history = make_history(10)

    with pytest.raises(ValueError):
        detect_invoice_anomaly(
            make_invoice(1050),
            history=history,
            contamination=0.6,
        )


def test_returns_invalid_invoice_when_total_is_missing():
    history = make_history(10)

    result = detect_invoice_anomaly(
        make_invoice(None),
        history=history,
    )

    assert result.status == "invalid_invoice"
    assert result.is_anomaly is None
    assert result.anomaly_score is None