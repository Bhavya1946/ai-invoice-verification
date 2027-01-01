"""Isolation Forest-based invoice anomaly detection."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest

from .database import InvoiceHistoryRecord, get_invoice_history
from .models import InvoiceData


MINIMUM_HISTORY_SIZE = 10


@dataclass(frozen=True)
class AnomalyResult:
    """Result of invoice anomaly analysis."""

    status: str
    anomaly_score: float | None
    is_anomaly: bool | None
    message: str


def _invoice_features(invoice: InvoiceData) -> list[float]:
    """Convert invoice values into numerical features."""

    total_amount = invoice.total_amount or 0.0
    net_amount = invoice.net_amount or 0.0
    tax_amount = invoice.tax_amount or 0.0
    line_item_count = len(invoice.line_items)

    return [
        np.log1p(max(total_amount, 0.0)),
        np.log1p(max(net_amount, 0.0)),
        np.log1p(max(tax_amount, 0.0)),
        float(line_item_count),
    ]


def detect_invoice_anomaly(
    invoice: InvoiceData,
    *,
    history: list[InvoiceHistoryRecord] | None = None,
    contamination: float = 0.10,
) -> AnomalyResult:
    """Compare an invoice with historical invoices using Isolation Forest.

    An anomaly is a signal for human review, not proof of fraud.
    """

    if not 0.0 < contamination <= 0.5:
        raise ValueError(
            "Contamination must be greater than 0 and at most 0.5."
        )

    if history is None:
        history = get_invoice_history()

    historical_invoices = [
        record.invoice
        for record in history
        if record.invoice.total_amount is not None
        and record.invoice.total_amount >= 0
    ]

    if len(historical_invoices) < MINIMUM_HISTORY_SIZE:
        return AnomalyResult(
            status="insufficient_history",
            anomaly_score=None,
            is_anomaly=None,
            message=(
                f"At least {MINIMUM_HISTORY_SIZE} historical invoices "
                "with valid total amounts are required."
            ),
        )

    if invoice.total_amount is None or invoice.total_amount < 0:
        return AnomalyResult(
            status="invalid_invoice",
            anomaly_score=None,
            is_anomaly=None,
            message="A valid invoice total amount is required.",
        )

    training_data = np.array(
        [
            _invoice_features(previous_invoice)
            for previous_invoice in historical_invoices
        ],
        dtype=float,
    )

    current_data = np.array(
        [_invoice_features(invoice)],
        dtype=float,
    )

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
    )

    model.fit(training_data)

    prediction = int(model.predict(current_data)[0])
    raw_score = float(model.decision_function(current_data)[0])

    return AnomalyResult(
        status="anomaly" if prediction == -1 else "normal",
        anomaly_score=round(raw_score, 4),
        is_anomaly=prediction == -1,
        message=(
            "Unusual invoice pattern detected. Manual review is recommended."
            if prediction == -1
            else "No unusual invoice pattern detected."
        ),
    )