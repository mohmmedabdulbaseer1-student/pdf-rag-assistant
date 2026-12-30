import os
import tempfile
import streamlit as st
from rag_engine import PDFRagEngine

st.set_page_config(page_title="PDF RAG Assistant | Baseer.ai", page_icon="📄", layout="centered")
st.title("📄 Hybrid PDF RAG Assistant")
st.caption("Upload any digital or scanned PDF and ask grounded questions with exact page citations.")

# Sidebar for PDF Upload
with st.sidebar:
    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    
    if uploaded_file is not None:
        store_name = f"{os.path.splitext(uploaded_file.name)[0]}_vectors.json"
        if "current_pdf" not in st.session_state or st.session_state.current_pdf != uploaded_file.name:
            with st.spinner("Reading & indexing PDF (OCR + Embeddings)..."):
                # Save uploaded file temporarily to pass path to PDFRagEngine
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                
                rag = PDFRagEngine(store_path=store_name)
                if not rag.load_store():
                    rag.ingest_pdf(tmp_path)
                os.remove(tmp_path)
                
                st.session_state.rag = rag
                st.session_state.current_pdf = uploaded_file.name
                st.session_state.messages = []
            st.success(f"Indexed: {uploaded_file.name}")

# Main Chat Area
if "rag" not in st.session_state:
    st.info("👈 Upload a PDF in the sidebar to start chatting with your document.")
else:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask a question about your PDF..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching document & generating answer..."):
                res = st.session_state.rag.ask(prompt)
                reply = f"{res['answer']}\n\n**Sources:** Pages `{res['pages']}`"
                st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})
