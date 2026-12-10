
import ollama

response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "user",
            "content": (
                "Extract the invoice number and total amount "
                "from: Invoice No: INV-101, Total: 2500"
            )
        }
    ]
)

print(response["message"]["content"])
