import argparse
import os

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

CHROMA_DIR = "./chroma_db"


def ingest_file(file_path: str, embedding) -> int:
    """Load one PDF or .txt file, chunk it, add to ChromaDB. Returns chunk count."""
    if file_path.lower().endswith(".pdf"):
        docs = PyPDFLoader(file_path).load()
    else:
        docs = TextLoader(file_path).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    Chroma.from_documents(chunks, embedding, persist_directory=CHROMA_DIR)
    return len(chunks)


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

    files = [
        f for f in os.listdir(docs_dir)
        if f.lower().endswith((".pdf", ".txt"))
        and os.path.isfile(os.path.join(docs_dir, f))
    ]
    if not files:
        raise SystemExit("No PDF or .txt files found in the specified directory.")

    print("Embedding chunks (this may take a moment on first run) ...")
    embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    total_chunks = 0
    for fname in files:
        total_chunks += ingest_file(os.path.join(docs_dir, fname), embedding)

    print(
        f"Loaded {len(files)} document(s) → {total_chunks} chunk(s) "
        f"→ persisted to {CHROMA_DIR}"
    )


if __name__ == "__main__":
    main()
