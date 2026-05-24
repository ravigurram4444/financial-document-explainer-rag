# Financial Document Explainer RAG

A Retrieval-Augmented Generation app that helps users understand financial documents such as loan agreements, credit card agreements, and bank terms.

## Features

- Upload PDF, DOCX, or TXT files
- Extract text from documents
- Chunk and embed document content
- Store vectors in ChromaDB
- Ask questions about the document
- Generate simple answers using Ollama
- Show source chunks for transparency

## Tech Stack

- Python
- Streamlit
- ChromaDB
- Sentence Transformers
- PyMuPDF
- python-docx
- Ollama
- Phi-3 Mini

## Run Locally

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull phi3:mini
streamlit run app.py
```

## Example Questions

- What happens if I miss a payment?
- Are there any hidden fees?
- What is the APR?
- What are the biggest risks?
- Can I repay early without penalty?

## Disclaimer

This project is for educational purposes only and does not provide legal or financial advice.