import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from ingest import ingest_file
from query import query_with_history

st.set_page_config(page_title="StudyRAG", page_icon="📚")
st.title("📚 StudyRAG")
st.caption("Upload your course notes and ask questions.")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


# ── Session state init ───────────────────────────────────────────────────────

if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = {}       # filename -> chunk count
if "messages" not in st.session_state:
    st.session_state.messages = []             # {"role", "content", "sources"}
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []         # [(human_str, ai_str), ...]


# ── Sidebar: file upload ─────────────────────────────────────────────────────

with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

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

    if st.session_state.messages:
        st.divider()
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.rerun()


# ── Main: chat interface ─────────────────────────────────────────────────────

if not st.session_state.get("ingested_files") and not os.path.isdir("./chroma_db"):
    st.info("Upload a document in the sidebar to get started.")
    st.stop()

# Replay prior messages so history survives Streamlit reruns
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                seen = set()
                for doc in msg["sources"]:
                    meta = doc.metadata
                    name = os.path.basename(meta.get("source", "unknown"))
                    page = meta.get("page")
                    label = f"**{name}**" + (f", page {page + 1}" if page is not None else "")
                    if label not in seen:
                        seen.add(label)
                        st.markdown(f"- {label}")

# New user input
question = st.chat_input("Ask a question about your notes...")

if question:
    # Render user bubble immediately
    with st.chat_message("user"):
        st.write(question)
    st.session_state.messages.append({"role": "user", "content": question, "sources": None})

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = query_with_history(
                question,
                st.session_state.chat_history,
                embedding=get_embedding(),
            )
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

    # Persist to session state
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["source_documents"],
    })
    st.session_state.chat_history.append((question, result["answer"]))
