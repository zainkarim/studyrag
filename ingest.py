import argparse
import os

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


def load_documents(docs_dir: str) -> list:
    docs = []
    for fname in os.listdir(docs_dir):
        fpath = os.path.join(docs_dir, fname)
        if not os.path.isfile(fpath):
            continue
        if fname.lower().endswith(".pdf"):
            docs.extend(PyPDFLoader(fpath).load())
        elif fname.lower().endswith(".txt"):
            docs.extend(TextLoader(fpath).load())
    return docs


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB")
    parser.add_argument(
        "--docs_dir",
        default="./docs",
        help="Directory containing PDF and/or .txt files (default: ./docs)",
    )
    args = parser.parse_args()

    docs_dir = args.docs_dir
    if not os.path.isdir(docs_dir):
        raise SystemExit(f"Directory not found: {docs_dir}")

    print(f"Loading documents from {docs_dir} ...")
    docs = load_documents(docs_dir)
    if not docs:
        raise SystemExit("No PDF or .txt files found in the specified directory.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    print("Embedding chunks (this may take a moment on first run) ...")
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    Chroma.from_documents(chunks, embedding, persist_directory="./chroma_db")

    # source files are tracked via Document metadata
    sources = {doc.metadata.get("source", "") for doc in docs}
    print(
        f"Loaded {len(sources)} document(s) → {len(chunks)} chunk(s) "
        f"→ persisted to ./chroma_db"
    )


if __name__ == "__main__":
    main()
