import os
import fitz
import docx
import chromadb
import requests
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
OLLAMA_MODEL = "qwen2.5:1.5b"

embedder = SentenceTransformer(EMBEDDING_MODEL)


def extract_text_from_pdf(file_path):
    text = ""
    pdf = fitz.open(file_path)

    for page_num, page in enumerate(pdf, start=1):
        page_text = page.get_text()
        text += f"\n\n[Page {page_num}]\n{page_text}"

    return text


def extract_text_from_docx(file_path):
    document = docx.Document(file_path)
    text = ""

    for para in document.paragraphs:
        if para.text.strip():
            text += para.text + "\n"

    return text


def extract_text_from_txt(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
        return file.read()


def extract_text(file_path):
    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":
        return extract_text_from_pdf(file_path)

    if extension == ".docx":
        return extract_text_from_docx(file_path)

    if extension == ".txt":
        return extract_text_from_txt(file_path)

    raise ValueError("Unsupported file type")


def chunk_text(text, chunk_size=900, overlap=150):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start = end - overlap

    return chunks


def create_vector_store(chunks):
    client = chromadb.PersistentClient(path="chroma_db")

    try:
        client.delete_collection("finance_docs")
    except Exception:
        pass

    collection = client.create_collection(name="finance_docs")
    embeddings = embedder.encode(chunks).tolist()

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"chunk_{i}" for i in range(len(chunks))]
    )

    return collection


def load_vector_store():
    client = chromadb.PersistentClient(path="chroma_db")
    return client.get_collection(name="finance_docs")


def retrieve_chunks(question, top_k=3):
    collection = load_vector_store()
    question_embedding = embedder.encode([question]).tolist()[0]

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k
    )

    return results["documents"][0]


def stream_ollama_answer(question, context_chunks):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are an AI financial document assistant.

Use only the provided document context.
Explain the answer in simple clear language.
Do not provide legal or financial advice.
If the answer is not present in the document, say:
"I could not find this information in the uploaded document."

Document context:
{context}

User question:
{question}

Answer format:
Direct Answer:
Simple Explanation:
Risks or Fees:
Source Evidence:
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": True
        },
        stream=True,
        timeout=120
    )

    response.raise_for_status()

    for line in response.iter_lines():
        if line:
            data = line.decode("utf-8")
            if '"response":"' in data:
                try:
                    import json
                    token = json.loads(data).get("response", "")
                    yield token
                except Exception:
                    continue
