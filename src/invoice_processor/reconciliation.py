
"""Rule-based three-way reconciliation for invoices, POs and GRNs."""

from difflib import SequenceMatcher


def _normalize(value):
    """Normalize text before comparing values."""
    return " ".join(str(value or "").lower().strip().split())


def _find_matching_item(description, items, used_indices):
    """Find the closest unused line item by description."""
    best_index = None
    best_score = 0.0

    for index, item in enumerate(items):
        if index in used_indices:
            continue

        score = SequenceMatcher(
            None,
            _normalize(description),
            _normalize(item.description),
        ).ratio()

        if score > best_score:
            best_score = score
            best_index = index

    if best_score < 0.75:
        return None, None

    used_indices.add(best_index)
    return items[best_index], best_score


def reconcile_documents(invoice, purchase_order, grn):
    """Compare invoice, purchase order and goods receipt note."""

    checks = []
    issues = []

    # 1. Check supplier names.
    supplier_match = (
        _normalize(invoice.supplier_name)
        == _normalize(purchase_order.supplier_name)
        == _normalize(grn.supplier_name)
    )

    checks.append({
        "check": "Supplier name",
        "status": "PASS" if supplier_match else "FAIL",
    })

    if not supplier_match:
        issues.append("Supplier names do not match.")

    # 2. Check purchase order references.
    invoice_po = _normalize(invoice.purchase_order_number)
    po_number = _normalize(purchase_order.purchase_order_number)
    grn_po = _normalize(grn.purchase_order_number)

    po_match = bool(invoice_po) and invoice_po == po_number == grn_po

    checks.append({
        "check": "Purchase order reference",
        "status": "PASS" if po_match else "FAIL",
    })

    if not po_match:
        issues.append("Purchase order references do not match.")

    # 3. Compare line items.
    used_po = set()
    used_grn = set()
    item_results = []

    for invoice_item in invoice.line_items:
        po_item, po_score = _find_matching_item(
            invoice_item.description,
            purchase_order.line_items,
            used_po,
        )

        grn_item, grn_score = _find_matching_item(
            invoice_item.description,
            grn.line_items,
            used_grn,
        )

        item_status = "PASS"
        details = []

        if po_item is None:
            item_status = "FAIL"
            details.append("Item missing from PO.")
        else:
            if (
                invoice_item.quantity is not None
                and po_item.quantity is not None
                and abs(invoice_item.quantity - po_item.quantity) > 0.001
            ):
                item_status = "FAIL"
                details.append("Invoice and PO quantities differ.")

            if (
                invoice_item.unit_price is not None
                and po_item.unit_price is not None
                and abs(invoice_item.unit_price - po_item.unit_price) > 0.01
            ):
                item_status = "FAIL"
                details.append("Invoice and PO unit prices differ.")

        if grn_item is None:
            item_status = "FAIL"
            details.append("Item missing from GRN.")
        elif (
            invoice_item.quantity is not None
            and grn_item.quantity_received is not None
            and invoice_item.quantity > grn_item.quantity_received
        ):
            item_status = "FAIL"
            details.append("Invoiced quantity exceeds received quantity.")

        if item_status == "FAIL":
            issues.append(
                f"{invoice_item.description}: " + " ".join(details)
            )

        item_results.append({
            "description": invoice_item.description,
            "po_match": po_item.description if po_item else "Not found",
            "grn_match": grn_item.description if grn_item else "Not found",
            "status": item_status,
            "details": " ".join(details) if details else "All checks passed.",
        })

    # 4. Compare invoice and PO total amounts.
    if (
        invoice.total_amount is not None
        and purchase_order.total_amount is not None
    ):
        amount_match = (
            abs(invoice.total_amount - purchase_order.total_amount) <= 0.01
        )

        checks.append({
            "check": "Invoice and PO total amount",
            "status": "PASS" if amount_match else "FAIL",
        })

        if not amount_match:
            issues.append("Invoice and PO total amounts differ.")

    overall_status = "VERIFIED" if not issues else "REVIEW"

    return {
        "status": overall_status,
        "checks": checks,
        "items": item_results,
        "issues": issues,
    }
