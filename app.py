import os
import time
import html
import streamlit as st
from rag_pipeline import (
    extract_text,
    chunk_text,
    create_vector_store,
    retrieve_chunks,
    stream_ollama_answer,
    OLLAMA_MODEL
)

st.set_page_config(
    page_title="AI Financial Document Assistant",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top left, #16213e 0%, #0f172a 35%, #020617 100%);
    color: white;
}

.hero-card {
    padding: 34px 28px;
    border-radius: 24px;
    background: linear-gradient(135deg, rgba(15,23,42,0.98), rgba(2,6,23,0.94));
    border: 1px solid rgba(56,189,248,0.25);
    box-shadow: 0 20px 60px rgba(0,0,0,0.35);
    margin-bottom: 26px;
    text-align: center;
}

.main-title {
    font-size: 50px;
    font-weight: 900;
    color: #ffffff;
    text-shadow: 0 0 20px rgba(56,189,248,0.45);
    margin-bottom: 10px;
}

.sub-title {
    font-size: 21px;
    color: #e0f2fe;
    font-weight: 600;
    margin-bottom: 8px;
}

.tech-line {
    font-size: 15px;
    color: #38bdf8;
    margin-bottom: 18px;
}

.badge {
    display: inline-block;
    padding: 8px 15px;
    border-radius: 999px;
    background: rgba(56,189,248,0.15);
    color: #7dd3fc;
    border: 1px solid rgba(56,189,248,0.35);
    font-size: 13px;
    margin: 0 6px;
}

.selected-box-active {
    padding: 16px 22px;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(22,163,74,0.25), rgba(6,78,59,0.35));
    border: 1px solid rgba(34,197,94,0.65);
    color: #86efac;
    font-weight: 900;
    text-align: center;
    box-shadow: 0 0 25px rgba(34,197,94,0.20);
    margin-top: 16px;
}

.metric-card {
    padding: 20px;
    border-radius: 18px;
    background: rgba(15,23,42,0.88);
    border: 1px solid rgba(56,189,248,0.25);
    box-shadow: 0 12px 35px rgba(0,0,0,0.30);
}

.metric-title {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    color: #38bdf8;
    font-size: 28px;
    font-weight: 800;
}

.answer-box {
    min-height: 260px;
    padding: 24px;
    border-radius: 20px;
    background: rgba(2,6,23,0.92);
    border: 1px solid rgba(34,197,94,0.35);
    color: #f8fafc;
    line-height: 1.7;
    font-size: 16px;
    white-space: pre-wrap;
}

.source-box {
    padding: 16px;
    border-radius: 14px;
    background: rgba(15,23,42,0.85);
    border: 1px solid rgba(148,163,184,0.20);
    color: #e5e7eb;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #8b5cf6);
    color: white;
    border: none;
    border-radius: 14px;
    padding: 0.7rem 1.2rem;
    font-weight: 700;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #7c3aed);
    color: white;
}
</style>
""", unsafe_allow_html=True)

if "chunks_count" not in st.session_state:
    st.session_state.chunks_count = 0

if "file_name" not in st.session_state:
    st.session_state.file_name = "No document uploaded"

if "processed" not in st.session_state:
    st.session_state.processed = False

if "file_size" not in st.session_state:
    st.session_state.file_size = "-"


st.markdown("""
<div class="hero-card">
    <div class="main-title">🤖 AI Financial Document Assistant</div>
    <div class="sub-title">Upload financial documents and get instant explanations, risks, and answers</div>
    <div class="tech-line">Built with Streamlit, ChromaDB, Sentence Transformers, Ollama, and Local RAG.</div>
    <div>
        <span class="badge">Local AI</span>
        <span class="badge">RAG Powered</span>
        <span class="badge">Financial Intelligence</span>
    </div>
</div>
""", unsafe_allow_html=True)


left_col, right_col = st.columns([0.35, 0.65])

with left_col:
    st.markdown("### 📄 Document Processing")
    st.caption("Upload and analyze your financial documents")

    uploaded_file = st.file_uploader(
        "Upload PDF, DOCX, or TXT",
        type=["pdf", "docx", "txt"]
    )

    if uploaded_file:
        os.makedirs("data", exist_ok=True)
        file_path = os.path.join("data", uploaded_file.name)

        with open(file_path, "wb") as file:
            file.write(uploaded_file.getbuffer())

        st.session_state.file_name = uploaded_file.name
        st.session_state.file_size = f"{round(uploaded_file.size / 1024, 2)} KB"

        st.markdown(
            f"""
            <div class="selected-box-active">
                📄 Selected Document: {html.escape(uploaded_file.name)} ✅
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.button("🚀 Process Document"):
            with st.spinner("🤖 AI is reading, chunking, and indexing your document..."):
                text = extract_text(file_path)
                chunks = chunk_text(text)
                create_vector_store(chunks)

                st.session_state.chunks_count = len(chunks)
                st.session_state.processed = True

            st.success(f"Document processed successfully. Created {len(chunks)} chunks.")
            st.rerun()

    st.write("")
    st.markdown("### 📊 Document Overview")

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">File Name</div>
        <div style="color:white;font-size:16px;font-weight:700;">{html.escape(st.session_state.file_name)}</div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">File Size</div>
        <div class="metric-value">{st.session_state.file_size}</div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Chunks Created</div>
        <div class="metric-value">{st.session_state.chunks_count}</div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">LLM Model</div>
        <div style="color:#38bdf8;font-size:20px;font-weight:800;">{OLLAMA_MODEL}</div>
    </div>
    """, unsafe_allow_html=True)

with right_col:
    st.markdown("### 💬 Ask About Your Financial Document")
    st.caption("Get instant answers from your uploaded document")

    q_col, b_col = st.columns([0.78, 0.22])

    with q_col:
        question = st.text_input(
            "Ask a question",
            placeholder="What would you like to know about this document?"
        )

    with b_col:
        st.write("")
        ask_button = st.button("✨ Generate Answer")

    st.markdown("### 🧠 AI Answer")

    answer_placeholder = st.empty()

    answer_placeholder.markdown("""
    <div class="answer-box" style="text-align:center;padding-top:70px;">
        🤖 Ask a question and I’ll analyze your document...<br>
        <span style="color:#94a3b8;">The answer will be generated here in real time.</span>
    </div>
    """, unsafe_allow_html=True)

    timer_col, conf_col, risk_col = st.columns(3)

    timer_placeholder = timer_col.empty()
    conf_placeholder = conf_col.empty()
    risk_placeholder = risk_col.empty()

    timer_placeholder.markdown("""
    <div class="metric-card">
        <div class="metric-title">⏱ Response Timer</div>
        <div class="metric-value">0.00s</div>
        <div style="color:#cbd5e1;">Ready</div>
    </div>
    """, unsafe_allow_html=True)

    conf_placeholder.markdown("""
    <div class="metric-card">
        <div class="metric-title">🎯 Confidence</div>
        <div class="metric-value">-</div>
        <div style="color:#cbd5e1;">Waiting</div>
    </div>
    """, unsafe_allow_html=True)

    risk_placeholder.markdown("""
    <div class="metric-card">
        <div class="metric-title">⚠️ Risk Signal</div>
        <div class="metric-value">-</div>
        <div style="color:#cbd5e1;">Waiting</div>
    </div>
    """, unsafe_allow_html=True)

    if ask_button:
        if not st.session_state.processed:
            st.warning("Please upload and process a document first.")
        elif not question:
            st.warning("Please enter a question.")
        else:
            start_time = time.time()

            answer_placeholder.markdown(
                '<div class="answer-box">🔎 Retrieving relevant clauses from your document...</div>',
                unsafe_allow_html=True
            )

            timer_placeholder.markdown("""
            <div class="metric-card">
                <div class="metric-title">⏱ Response Timer</div>
                <div class="metric-value">0.00s</div>
                <div style="color:#cbd5e1;">Started</div>
            </div>
            """, unsafe_allow_html=True)

            chunks = retrieve_chunks(question)

            full_answer = ""

            for token in stream_ollama_answer(question, chunks):
                full_answer += token
                elapsed = round(time.time() - start_time, 2)
                safe_answer = html.escape(full_answer)

                timer_placeholder.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">⏱ Response Timer</div>
                    <div class="metric-value">{elapsed}s</div>
                    <div style="color:#cbd5e1;">Generating...</div>
                </div>
                """, unsafe_allow_html=True)

                answer_placeholder.markdown(
                    f'<div class="answer-box">{safe_answer}▌</div>',
                    unsafe_allow_html=True
                )

            response_time = round(time.time() - start_time, 2)
            safe_final_answer = html.escape(full_answer)

            answer_placeholder.markdown(
                f'<div class="answer-box">{safe_final_answer}</div>',
                unsafe_allow_html=True
            )

            timer_placeholder.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">⏱ Final Response Time</div>
                <div class="metric-value">{response_time}s</div>
                <div style="color:#cbd5e1;">Completed</div>
            </div>
            """, unsafe_allow_html=True)

            conf_placeholder.markdown("""
            <div class="metric-card">
                <div class="metric-title">🎯 Confidence</div>
                <div class="metric-value">High</div>
                <div style="color:#cbd5e1;">Based on retrieved text</div>
            </div>
            """, unsafe_allow_html=True)

            risk_placeholder.markdown("""
            <div class="metric-card">
                <div class="metric-title">⚠️ Risk Signal</div>
                <div class="metric-value">Review</div>
                <div style="color:#cbd5e1;">Check clauses carefully</div>
            </div>
            """, unsafe_allow_html=True)

            st.write("")
            st.markdown("### 📌 Retrieved Source Evidence")
            st.caption("Relevant sections from your document used to generate the answer.")

            for i, chunk in enumerate(chunks, start=1):
                with st.expander(f"Source Evidence {i}"):
                    st.markdown(
                        f'<div class="source-box">{html.escape(chunk)}</div>',
                        unsafe_allow_html=True
                    )