import os
import streamlit as st
from rag_pipeline import extract_text, chunk_text, create_vector_store, retrieve_chunks, ask_ollama

st.set_page_config(
    page_title="Financial Document Explainer RAG",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Financial Document Explainer RAG")
st.write("Upload a financial document and ask questions in simple English.")

uploaded_file = st.file_uploader(
    "Upload PDF, DOCX, or TXT file",
    type=["pdf", "docx", "txt"]
)

if uploaded_file:
    os.makedirs("data", exist_ok=True)
    file_path = os.path.join("data", uploaded_file.name)

    with open(file_path, "wb") as file:
        file.write(uploaded_file.getbuffer())

    st.success(f"Uploaded: {uploaded_file.name}")

    if st.button("Process Document"):
        with st.spinner("Reading, chunking, and embedding document..."):
            text = extract_text(file_path)
            chunks = chunk_text(text)
            create_vector_store(chunks)

        st.success(f"Document processed successfully. Created {len(chunks)} chunks.")

st.divider()

question = st.text_input(
    "Ask a question about your document",
    placeholder="Example: What happens if I miss a payment?"
)

if st.button("Get Answer"):
    if not question:
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving relevant clauses and generating answer..."):
            chunks = retrieve_chunks(question)
            answer = ask_ollama(question, chunks)

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Source Chunks")
        for i, chunk in enumerate(chunks, start=1):
            with st.expander(f"Source Chunk {i}"):
                st.write(chunk)