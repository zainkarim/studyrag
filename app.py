import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from ingest import ingest_file
from query import query as rag_query

st.set_page_config(page_title="StudyRAG", page_icon="📚")
st.title("📚 StudyRAG")
st.caption("Upload your course notes and ask questions.")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


# ── Sidebar: file upload ─────────────────────────────────────────────────────

with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if "ingested_files" not in st.session_state:
        st.session_state.ingested_files = {}  # filename -> chunk count

    if uploaded:
        for f in uploaded:
            if f.name not in st.session_state.ingested_files:
                suffix = os.path.splitext(f.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(f.read())
                    tmp_path = tmp.name
                try:
                    with st.spinner(f"Ingesting {f.name}..."):
                        n_chunks = ingest_file(tmp_path, get_embedding())
                    st.session_state.ingested_files[f.name] = n_chunks
                    st.success(f"{f.name}: {n_chunks} chunks ingested")
                finally:
                    os.unlink(tmp_path)

    if st.session_state.ingested_files:
        st.divider()
        st.markdown("**Ingested documents**")
        for name, count in st.session_state.ingested_files.items():
            st.markdown(f"- {name} ({count} chunks)")


# ── Main: query ──────────────────────────────────────────────────────────────

if not st.session_state.get("ingested_files") and not os.path.isdir("./chroma_db"):
    st.info("Upload a document in the sidebar to get started.")
    st.stop()

question = st.text_input("Ask a question about your notes", placeholder="e.g. What is ray tracing?")

if question:
    with st.spinner("Searching and generating answer..."):
        result = rag_query(question, embedding=get_embedding())

    st.markdown("### Answer")
    st.write(result["answer"])

    with st.expander("Sources"):
        seen = set()
        for doc in result["source_documents"]:
            meta = doc.metadata
            name = os.path.basename(meta.get("source", "unknown"))
            page = meta.get("page")
            label = f"**{name}**" + (f", page {page + 1}" if page is not None else "")
            if label not in seen:
                seen.add(label)
                st.markdown(f"- {label}")
