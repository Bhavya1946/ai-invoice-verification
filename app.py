
"""Streamlit entry point for the AI Invoice Processor."""

from functools import partial
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

# Allow imports from the local src directory.
sys.path.insert(0, str(Path(__file__).parent / "src"))

from invoice_processor.ai_extractor import (
    extract_invoice_with_ai,
    extract_purchase_order_with_ai,
    extract_grn_with_ai,
) # noqa: E402
from invoice_processor.config import load_settings  # noqa: E402
from invoice_processor.database import (  # noqa: E402
    find_previous_invoice,
    save_invoice_history,
)
from invoice_processor.anomaly_detector import detect_invoice_anomaly  # noqa: E402
from invoice_processor.customer_profiles import (  # noqa: E402
    CUSTOMER_PROFILES,
    CustomerProfile,
)
from invoice_processor.duplicate_detector import (  # noqa: E402
    find_duplicate_invoices,
    find_semantic_duplicates,
)
from invoice_processor.exporters import (  # noqa: E402
    to_accuracy_csv_bytes,
    to_csv_bytes,
    to_line_items_csv_bytes,
    to_xlsx_bytes,
)
from invoice_processor.metrics import (  # noqa: E402
    compare_invoice_fields,
    field_accuracy_percent,
)
from invoice_processor.models import (  # noqa: E402
    ExtractedInvoice,
    InvoiceData,
    InvoiceLineItem,
    ProcessedInvoice,
    ProcessingMetrics,
    PurchaseOrderData,
    GRNData,
)
from invoice_processor.validation import validate_invoice  # noqa: E402
from invoice_processor.workflow import (
    extract_invoice_text,
    process_extracted_invoice,
    process_purchase_order,
    process_grn,
)
from invoice_processor.reconciliation import reconcile_documents


SUMMARY_COLUMNS = [
    "supplier_name",
    "supplier_tax_id",
    "invoice_number",
    "invoice_date",
    "due_date",
    "currency",
    "net_amount",
    "tax_amount",
    "total_amount",
    "purchase_order_number",
    "products_services_summary",
    "confidence_notes",
]

NUMBER_FIELDS = {
    "net_amount",
    "tax_amount",
    "total_amount",
}

LINE_ITEM_COLUMNS = [
    "description",
    "item_type",
    "quantity",
    "unit",
    "unit_price",
    "net_amount",
    "tax_rate_percent",
    "tax_amount",
    "total_amount",
    "service_period_start",
    "service_period_end",
]

LINE_ITEM_NUMBER_FIELDS = {
    "quantity",
    "unit_price",
    "net_amount",
    "tax_rate_percent",
    "tax_amount",
    "total_amount",
}


def _display_value(value: object) -> object:
    """Convert typed values into editable table-friendly values."""

    if value is None:
        return ""

    if hasattr(value, "isoformat"):
        return value.isoformat()  # type: ignore[union-attr]

    return value


def _clean(value: object, *, numeric: bool = False) -> object:
    """Convert blank/NaN cells into None and coerce numeric cells."""

    if value is None:
        return None

    if not isinstance(value, (list, dict)):
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

    if isinstance(value, str) and not value.strip():
        return None

    return float(value) if numeric else value


def display_processing_metrics(
    result: ProcessedInvoice,
    reviewed: InvoiceData,
) -> None:
    """Display processing time, token, cost, and review metrics."""

    metrics = getattr(
        result,
        "processing_metrics",
        ProcessingMetrics(),
    )

    comparisons = compare_invoice_fields(
        result.invoice,
        reviewed,
    )

    agreement = field_accuracy_percent(comparisons)

    corrected_fields = [
        comparison.field_name
        for comparison in comparisons
        if not comparison.correct
    ]

    total_seconds = (
        metrics.local_extraction_seconds
        + metrics.ai_processing_seconds
    )

    if metrics.estimated_cost_usd is None:
        cost_display = "Unavailable"
    else:
        cost_display = f"${metrics.estimated_cost_usd:.6f}"

    if metrics.extraction_method == "ocr":
        method_display = "Local OCR (Tesseract)"
    else:
        method_display = "Digital text extraction"

    with st.expander("Processing measurements"):
        st.caption(
            "Review agreement assumes every displayed field has been "
            "checked against the original invoice."
        )

        agreement_column, time_column, cost_column = st.columns(3)

        with agreement_column:
            st.metric(
                "Field agreement after review",
                f"{agreement:.2f}%",
            )

        with time_column:
            st.metric(
                "Total processing time",
                f"{total_seconds:.2f} seconds",
            )

        with cost_column:
            st.metric(
                "Estimated API cost",
                cost_display,
            )

        st.write(f"**Reading method:** {method_display}")

        st.write(
            f"**Local extraction time:** "
            f"{metrics.local_extraction_seconds:.4f} seconds"
        )

        st.write(
            f"**AI processing time:** "
            f"{metrics.ai_processing_seconds:.4f} seconds"
        )

        st.write(f"**Model:** {metrics.model or 'Not recorded'}")
        st.write(f"**Input tokens:** {metrics.input_tokens:,}")

        st.write(
            f"**Cached input tokens:** "
            f"{metrics.cached_input_tokens:,}"
        )

        st.write(f"**Output tokens:** {metrics.output_tokens:,}")
        st.write(f"**Total tokens:** {metrics.total_tokens:,}")

        if corrected_fields:
            st.warning(
                "Fields corrected during review: "
                + ", ".join(corrected_fields)
            )
        else:
            st.success(
                "No fields have been corrected during review."
            )


def review_invoice(
    result: ProcessedInvoice,
    index: int,
    fallback_source_text: str = "",
    *,
    profile: CustomerProfile,
) -> ProcessedInvoice | None:
    """Render editable invoice fields and validate the reviewed invoice."""

    invoice = result.invoice

    source_text = getattr(
        result,
        "source_text",
        fallback_source_text,
    )

    st.subheader(result.source_filename)

    st.caption(
        f"Validation profile: {profile.display_name}"
    )

    summary = pd.DataFrame(
        [
            {
                field: _display_value(
                    getattr(invoice, field, None)
                )
                for field in SUMMARY_COLUMNS
            }
        ]
    )

    edited_summary = st.data_editor(
        summary,
        key=f"summary_{index}",
        hide_index=True,
        use_container_width=True,
        column_config={
            "net_amount": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "tax_amount": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "total_amount": st.column_config.NumberColumn(
                format="%.2f"
            ),
        },
    )

    st.markdown("**Invoice line items**")

    st.caption(
        "Review the extracted products and services. "
        "You can add or remove rows."
    )

    line_item_rows = [
        {
            field: getattr(item, field, None)
            for field in LINE_ITEM_COLUMNS
        }
        for item in getattr(invoice, "line_items", [])
    ]

    line_items_dataframe = pd.DataFrame(
        line_item_rows,
        columns=LINE_ITEM_COLUMNS,
    )

    edited_line_items = st.data_editor(
        line_items_dataframe,
        key=f"line_items_{index}",
        hide_index=True,
        use_container_width=True,
        num_rows="dynamic",
        column_config={
            "description": st.column_config.TextColumn(
                "Description",
                required=False,
            ),
            "item_type": st.column_config.SelectboxColumn(
                "Type",
                options=["product", "service", "other"],
                required=False,
            ),
            "quantity": st.column_config.NumberColumn(
                "Quantity",
                format="%.2f",
            ),
            "unit": st.column_config.TextColumn("Unit"),
            "unit_price": st.column_config.NumberColumn(
                "Unit price",
                format="%.2f",
            ),
            "net_amount": st.column_config.NumberColumn(
                "Net amount",
                format="%.2f",
            ),
            "tax_rate_percent": st.column_config.NumberColumn(
                "Tax rate %",
                format="%.2f",
            ),
            "tax_amount": st.column_config.NumberColumn(
                "Tax amount",
                format="%.2f",
            ),
            "total_amount": st.column_config.NumberColumn(
                "Total amount",
                format="%.2f",
            ),
            "service_period_start": st.column_config.DateColumn(
                "Service start",
                format="YYYY-MM-DD",
            ),
            "service_period_end": st.column_config.DateColumn(
                "Service end",
                format="YYYY-MM-DD",
            ),
        },
    )

    try:
        row = edited_summary.iloc[0].to_dict()

        cleaned_summary = {
            field: _clean(
                row.get(field),
                numeric=field in NUMBER_FIELDS,
            )
            for field in SUMMARY_COLUMNS
        }

        cleaned_line_items: list[InvoiceLineItem] = []

        for _, item_row in edited_line_items.iterrows():
            item_values = {
                field: _clean(
                    item_row.get(field),
                    numeric=field in LINE_ITEM_NUMBER_FIELDS,
                )
                for field in LINE_ITEM_COLUMNS
            }

            # Ignore completely empty rows.
            if all(
                value is None
                for value in item_values.values()
            ):
                continue

            if item_values["description"] is None:
                item_values["description"] = ""

            cleaned_line_items.append(
                InvoiceLineItem.model_validate(item_values)
            )

        cleaned_summary["line_items"] = cleaned_line_items

        reviewed = InvoiceData.model_validate(cleaned_summary)

    except (ValueError, TypeError) as exc:
        st.error(
            f"Please correct an invalid value: {exc}"
        )
        return None

    # Validate the corrected invoice.
    issues = validate_invoice(
        reviewed,
        source_text,
        profile=profile,
    )
    st.session_state[f"verification_status_{index}"] = (
        "verified" if not issues else "review"
    )

    if not issues:
        st.success("Validation passed.")
    else:
        for issue in issues:
            message = f"{issue.field}: {issue.message}"

            if issue.severity == "error":
                st.error(message)
            else:
                st.warning(message)

    display_processing_metrics(
        result,
        reviewed,
    )

    return ProcessedInvoice(
        source_filename=result.source_filename,
        invoice=reviewed,
        customer_profile_key=profile.key,
        source_text=source_text,
        processing_metrics=getattr(
            result,
            "processing_metrics",
            ProcessingMetrics(),
        ),
    )


def main() -> None:
    """Run the Streamlit application."""

    st.set_page_config(
        page_title="AI Invoice Processor",
        page_icon="🧾",
        layout="wide",
    )

    st.title("🧾 AI Invoice Processor")

    st.write(
        "Upload PDF, JPG, JPEG or PNG invoices, extract structured "
        "fields with AI, review the values, and download the results. "
        "Scanned PDFs and images are processed locally with OCR when needed."
    )

    settings = load_settings()

    # Store extraction and processing results in Streamlit session state.
    if "extracted_documents" not in st.session_state:
        st.session_state["extracted_documents"] = []

    if "extraction_errors" not in st.session_state:
        st.session_state["extraction_errors"] = []

    if "processed_invoices" not in st.session_state:
        st.session_state["processed_invoices"] = []

    if "processing_errors" not in st.session_state:
        st.session_state["processing_errors"] = []

    if "invoice_history_saved" not in st.session_state:
        st.session_state["invoice_history_saved"] = False
    if "processed_purchase_orders" not in st.session_state:
        st.session_state["processed_purchase_orders"] = []
    if "processed_grns" not in st.session_state:
        st.session_state["processed_grns"] = []

    if "grn_errors" not in st.session_state:
        st.session_state["grn_errors"] = []

    if "purchase_order_errors" not in st.session_state:
        st.session_state["purchase_order_errors"] = []

    # Sidebar settings and document upload.
    with st.sidebar:
        st.header("Settings")

        st.info(
            "AI runs using Google Gemini Cloud API."
        )

        default_model = settings.gemini_model

        model = st.text_input(
            "Gemini model",
            value=default_model,
        )

        selected_profile_key = st.selectbox(
            "Customer profile",
            options=list(CUSTOMER_PROFILES),
            format_func=lambda profile_key: (
                CUSTOMER_PROFILES[profile_key].display_name
            ),
            help=(
                "Controls which invoice fields are required "
                "during validation."
            ),
        )

        selected_profile = CUSTOMER_PROFILES[
            selected_profile_key
        ]

        st.caption(selected_profile.description)

        st.caption(
            "Invoice text is sent to Google's Gemini API for AI extraction."
        )

        uploads = st.file_uploader(
            "Choose one or more invoices (PDF, JPG, JPEG, PNG)",
            type=["pdf", "jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )

        extract_clicked = st.button(
            "1. Extract and preview text",
            type="primary",
            disabled=not uploads,
        )
        st.divider()
        st.subheader("Purchase Order Upload")

        po_uploads = st.file_uploader(
            "Upload purchase orders (PDF, JPG, JPEG, PNG)",
            type=["pdf", "jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="purchase_order_uploads",
        )

        process_po_clicked = st.button(
            "Extract Purchase Orders using AI",
            disabled=not po_uploads,
        )

        if process_po_clicked:
            po_results = []
            po_errors = []

            po_extractor = partial(
                extract_purchase_order_with_ai,
                api_key=settings.gemini_api_key,
                model=model,
            )

            with st.spinner("Extracting purchase orders using Gemini..."):
                for upload in po_uploads:
                    try:
                        result = process_purchase_order(
                            upload.getvalue(),
                            upload.name,
                            po_extractor,
                        )
                        po_results.append(
                            (upload.name, result)
                        )

                    except Exception as exc:
                        po_errors.append(
                            f"{upload.name}: {exc}"
                        )

            st.session_state["processed_purchase_orders"] = (
                po_results
            )
            st.session_state["purchase_order_errors"] = (
                po_errors
            )
        st.divider()
        st.subheader("Goods Receipt Note Upload")

        grn_uploads = st.file_uploader(
            "Upload GRNs (PDF, JPG, JPEG, PNG)",
            type=["pdf", "jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="grn_uploads",
        )

        process_grn_clicked = st.button(
            "Extract GRNs using AI",
            disabled=not grn_uploads,
        )

        if process_grn_clicked:
            grn_results = []
            grn_errors = []

            grn_extractor = partial(
                extract_grn_with_ai,
                api_key=settings.gemini_api_key,
                model=model,
            )

            with st.spinner("Extracting GRNs using Gemini..."):
                for upload in grn_uploads:
                    try:
                        result = process_grn(
                            upload.getvalue(),
                            upload.name,
                            grn_extractor,
                        )
                        grn_results.append((upload.name, result))
                    except Exception as exc:
                        grn_errors.append(f"{upload.name}: {exc}")

            st.session_state["processed_grns"] = grn_results
            st.session_state["grn_errors"] = grn_errors

        if extract_clicked:
            extracted_documents: list[ExtractedInvoice] = []
            errors: list[str] = []

            with st.spinner(
                "Reading invoice documents locally..."
            ):
                for upload in uploads:
                    try:
                        document = extract_invoice_text(
                            upload.getvalue(),
                            upload.name,
                        )
                        extracted_documents.append(document)

                    except Exception as exc:
                        errors.append(
                            f"{upload.name}: {exc}"
                        )

            st.session_state["extracted_documents"] = (
                extracted_documents
            )

            st.session_state["extraction_errors"] = errors

            # Clear results from the previous batch.
            st.session_state["processed_invoices"] = []
            st.session_state["processing_errors"] = []
            st.session_state["invoice_history_saved"] = False
    # Display purchase order extraction results.
        # Display purchase order extraction results.
    st.divider()
    st.header("Purchase Order Results")

    
    
          

    for error in st.session_state["purchase_order_errors"]:
        st.error(error)

    for filename, po in st.session_state["processed_purchase_orders"]:
        with st.expander(filename, expanded=True):
            st.write("**PO Number:**", po.purchase_order_number)
            st.write("**Supplier:**", po.supplier_name)
            st.write("**Order Date:**", str(po.order_date or "Not found"))
            st.write("**Currency:**", po.currency or "Not found")
            st.write("**Total Amount:**", po.total_amount)

            st.write("**PO Line Items**")

            if po.line_items:
                st.dataframe(
                    pd.DataFrame(
                        [item.model_dump(mode="json") for item in po.line_items]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.warning("No line items were extracted.")

            if po.confidence_notes:
                st.caption(po.confidence_notes)
        # Display GRN extraction results.
    st.divider()
    st.header("Goods Receipt Note Results")

    for error in st.session_state["grn_errors"]:
        st.error(error)

    for filename, grn in st.session_state["processed_grns"]:
        with st.expander(filename, expanded=True):
            st.write("**GRN Number:**", grn.grn_number)
            st.write(
                "**PO Number:**",
                grn.purchase_order_number,
            )
            st.write("**Supplier:**", grn.supplier_name)
            st.write(
                "**Received Date:**",
                str(grn.received_date or "Not found"),
            )

            st.write("**Received Items**")

            if grn.line_items:
                st.dataframe(
                    pd.DataFrame([
                        item.model_dump(mode="json")
                        for item in grn.line_items
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.warning("No GRN line items were extracted.")

            if grn.confidence_notes:
                st.caption(grn.confidence_notes)
    # Display document extraction errors.
    for error in st.session_state["extraction_errors"]:
        st.error(error)

    extracted_documents = st.session_state[
        "extracted_documents"
    ]

    # Preview extracted text before sending it to AI.
    if extracted_documents:
        st.divider()
        st.header("Check the extracted text")

        for index, document in enumerate(extracted_documents):
            with st.expander(
                document.source_filename,
                expanded=index == 0,
            ):
                if document.extraction_method == "ocr":
                    st.caption(
                        "Reading method: Local OCR (Tesseract)"
                    )
                else:
                    st.caption(
                        "Reading method: Digital text extraction"
                    )

                preview_limit = 4_000
                preview = document.text[:preview_limit]

                st.text_area(
                    "Extracted text preview",
                    value=preview,
                    height=260,
                    disabled=True,
                    key=f"preview_{index}",
                )

                if len(document.text) > preview_limit:
                    st.caption(
                        f"Showing the first {preview_limit:,} of "
                        f"{len(document.text):,} characters."
                    )
                else:
                    st.caption(
                        f"Showing all {len(document.text):,} "
                        "extracted characters."
                    )

    # AI extraction button.
    st.subheader("Process invoices")

    ai_extract_clicked = st.button(
        "2. Continue with AI extraction",
        disabled=not extracted_documents,
        type="primary",
    )

    if ai_extract_clicked:
        results: list[ProcessedInvoice] = []
        errors: list[str] = []

        ai_extractor = partial(
            extract_invoice_with_ai,
            api_key=settings.gemini_api_key,
            model=model,
        )

        with st.spinner(
            "Extracting invoices using Gemini AI..."
        ):
            for document in extracted_documents:
                try:
                    result = process_extracted_invoice(
                        document,
                        ai_extractor,
                    )
                    results.append(result)

                except Exception as exc:
                    errors.append(
                        f"{document.source_filename}: {exc}"
                    )

        st.session_state["processed_invoices"] = results
        st.session_state["processing_errors"] = errors

    # Display AI-processing errors.
    for error in st.session_state["processing_errors"]:
        st.error(error)

    results = st.session_state["processed_invoices"]

    # Review extracted invoices.
    if results:
        st.divider()
        st.header("Review extracted values")

        st.info(
            "Edit any field that needs correction. "
            "Validation updates automatically."
        )

        reviewed_results: list[ProcessedInvoice] = []
        st.session_state["reviewed_invoices"] = {}

        source_text_by_filename = {
            document.source_filename: document.text
            for document in extracted_documents
        }

        for index, result in enumerate(results):
            with st.container(border=True):
                reviewed = review_invoice(
                    result,
                    index,
                    source_text_by_filename.get(
                        result.source_filename,
                        "",
                    ),
                    profile=selected_profile,
                )

                if reviewed is not None:
                    reviewed_results.append(reviewed)

                    st.session_state["reviewed_invoices"][
                        result.source_filename
                    ] = reviewed

        # Run duplicate detection and exports after review.
        if len(reviewed_results) == len(results):
            # Three-way reconciliation.
            st.divider()
            st.header("Three-Way Reconciliation")

            if (
                reviewed_results
                and st.session_state["processed_purchase_orders"]
                and st.session_state["processed_grns"]
            ):
                invoice = reviewed_results[0].invoice
                purchase_order = (
                    st.session_state["processed_purchase_orders"][0][1]
                )
                grn = st.session_state["processed_grns"][0][1]

                reconciliation = reconcile_documents(
                    invoice,
                    purchase_order,
                    grn,
                )
                st.write("Invoice PO Number:", invoice.purchase_order_number)
                st.write("Purchase Order Number:", purchase_order.purchase_order_number)
                st.write("GRN PO Number:", grn.purchase_order_number)

                if reconciliation["status"] == "VERIFIED":
                    st.success("Three-way reconciliation passed!")
                else:
                    st.warning("Reconciliation requires manual review.")

                st.write("**Document checks**")
                st.dataframe(
                    pd.DataFrame(reconciliation["checks"]),
                    use_container_width=True,
                    hide_index=True,
                )

                st.write("**Line-item comparison**")
                st.dataframe(
                    pd.DataFrame(reconciliation["items"]),
                    use_container_width=True,
                    hide_index=True,
                )

                if reconciliation["issues"]:
                    st.write("**Issues found**")
                    for issue in reconciliation["issues"]:
                        st.warning(issue)

            else:
                st.info(
                    "Upload and extract at least one invoice, "
                    "one purchase order and one GRN to run reconciliation."
                )
            
            duplicates = find_duplicate_invoices(reviewed_results)
            semantic_duplicates = find_semantic_duplicates(reviewed_results)

            st.subheader("Duplicate invoice check")

            if duplicates:
                for duplicate in duplicates:
                    st.warning(
                        f"Exact duplicate: {duplicate.duplicate_filename} "
                        f"matches {duplicate.original_filename}. "
                        "Same supplier identity and invoice number."
                    )
            else:
                st.success("No exact duplicate invoices detected.")

            st.subheader("Semantic duplicate check")

            if semantic_duplicates:
                for duplicate in semantic_duplicates:
                    st.warning(
                        f"Possible semantic duplicate: "
                        f"{duplicate.duplicate_filename} matches "
                        f"{duplicate.original_filename}. "
                        f"Similarity: {duplicate.similarity:.2%}"
                    )
            else:
                st.success("No semantic duplicates detected.")

            # Detect unusual invoice patterns using saved invoice history.
            st.subheader("Invoice anomaly detection")
            st.caption(
                "Isolation Forest compares invoice amounts and line-item "
                "counts with saved history. An anomaly is a review signal, "
                "not proof of fraud."
            )

            for reviewed in reviewed_results:
                anomaly = detect_invoice_anomaly(reviewed.invoice)

                if anomaly.status == "insufficient_history":
                    st.info(
                        f"{reviewed.source_filename}: {anomaly.message}"
                    )
                elif anomaly.status == "invalid_invoice":
                    st.warning(
                        f"{reviewed.source_filename}: {anomaly.message}"
                    )
                elif anomaly.is_anomaly:
                    st.warning(
                        f"{reviewed.source_filename}: {anomaly.message} "
                        f"Anomaly score: {anomaly.anomaly_score}"
                    )
                else:
                    st.success(
                        f"{reviewed.source_filename}: {anomaly.message} "
                        f"Anomaly score: {anomaly.anomaly_score}"
                    )

            # Check previously saved invoices in SQLite history.
            st.subheader("Previous invoice history")

            for index, reviewed in enumerate(reviewed_results):
                previous = find_previous_invoice(
                    reviewed.invoice
                )

                if previous is None:
                    st.success(
                        f"{reviewed.source_filename}: "
                        "No previous invoice record found."
                    )
                    continue

                st.warning(
                    f"{reviewed.source_filename}: "
                    "A matching invoice was found in history."
                )

                st.write(
                    f"**Previous file:** "
                    f"{previous.source_filename}"
                )
                st.write(
                    f"**Previous verification status:** "
                    f"{previous.verification_status}"
                )
                st.write(
                    f"**Payment status:** "
                    f"{previous.payment_status}"
                )

                if (
                    previous.verification_status == "verified"
                    and previous.payment_status == "unpaid"
                ):
                    st.info(
                        "This invoice was verified earlier. "
                        "Would you like to verify it again?"
                    )

                    st.radio(
                        "Choose whether to continue:",
                        ["Verify again", "Skip this invoice"],
                        key=f"history_choice_{index}",
                    )

                elif previous.payment_status in {
                    "paid",
                    "processing",
                }:
                    st.warning(
                        "This invoice was already paid or is "
                        "being processed for payment. "
                        "It requires manual review."
                    )
            st.subheader("Save invoice history")

            if st.button(
            "Save reviewed invoices to database",
             key="save_invoice_history",
            type="primary",
             disabled=st.session_state["invoice_history_saved"],):
                saved_count = 0
                skipped_count = 0

                for index, reviewed in enumerate(reviewed_results):
                    previous = find_previous_invoice(reviewed.invoice)

                    # Respect the user's choice for previously verified invoices.
                    if (
                        previous
                        and previous.verification_status == "verified"
                        and previous.payment_status == "unpaid"
                    ):
                        choice = st.session_state.get(
                            f"history_choice_{index}",
                            "Verify again",
                        )

                        if choice == "Skip this invoice":
                            skipped_count += 1
                            continue

                    status = st.session_state.get(
                        f"verification_status_{index}",
                        "review",
                    )

                    payment_status = "unpaid"

                    # Previously paid or processing invoices need manual review.
                    if previous and previous.payment_status in {
                        "paid",
                        "processing",
                    }:
                        status = "review"
                        payment_status = previous.payment_status

                    save_invoice_history(
                        reviewed.source_filename,
                        reviewed.invoice,
                        verification_status=status,
                        payment_status=payment_status,
                    )

                    saved_count += 1
                st.session_state["invoice_history_saved"] = True
                st.success(
                    f"Saved {saved_count} invoice record(s)."
                )

                if skipped_count:
                    st.info(
                        f"Skipped {skipped_count} previously verified invoice(s)."
                    )

            st.subheader("Export reviewed results")
            (
                csv_column,
                line_items_column,
                xlsx_column,
                accuracy_column,
            ) = st.columns(4)

            with csv_column:
                st.download_button(
                    "Download invoice CSV",
                    data=to_csv_bytes(reviewed_results),
                    file_name="invoice_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            with line_items_column:
                st.download_button(
                    "Download line-item CSV",
                    data=to_line_items_csv_bytes(reviewed_results),
                    file_name="invoice_line_items.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            with xlsx_column:
                st.download_button(
                    "Download Excel report",
                    data=to_xlsx_bytes(
                        reviewed_results,
                        original_results=results,
                    ),
                    file_name="invoice_results.xlsx",
                    mime=(
                        "application/vnd.openxmlformats-officedocument."
                        "spreadsheetml.sheet"
                    ),
                    use_container_width=True,
                )

            with accuracy_column:
                st.download_button(
                    "Download accuracy CSV",
                    data=to_accuracy_csv_bytes(
                        results,
                        reviewed_results,
                    ),
                    file_name="invoice_accuracy.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
