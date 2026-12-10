import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from invoice_processor.ai_extractor import extract_invoice_with_ai

result = extract_invoice_with_ai(
    """
    Invoice Number: INV-101
    Supplier: ABC Technologies
    Invoice Date: 2026-10-10
    Net Amount: 1000
    Tax Amount: 180
    Total Amount: 1180
    """,
    model="llama3.2:3b",
)

print("Invoice extraction successful!")
print(result.invoice)
print(result.metrics)