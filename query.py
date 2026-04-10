import argparse
import os

from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


CHROMA_DIR = "./chroma_db"

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Use the following excerpts from course notes to answer the question. "
     "If the answer is not contained in the excerpts, say "
     "\"I don't have enough information to answer that.\"\n\n"
     "Context:\n{context}"),
    ("human", "{input}"),
])


def query(question: str, k: int = 4, embedding=None) -> dict:
    if embedding is None:
        embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding)
    docs = db.similarity_search(question, k=k)

    context = "\n\n".join(doc.page_content for doc in docs)
    messages = PROMPT.format_messages(context=context, input=question)

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    answer = llm.invoke(messages).content

    return {"answer": answer, "source_documents": docs}


def format_sources(source_docs: list) -> str:
    seen = []
    for doc in source_docs:
        meta = doc.metadata
        source = os.path.basename(meta.get("source", "unknown"))
        page = meta.get("page")
        entry = f"  - {source}" + (f", page {page + 1}" if page is not None else "")
        if entry not in seen:
            seen.append(entry)
    return "\n".join(seen)


def main():
    parser = argparse.ArgumentParser(description="Query your StudyRAG knowledge base")
    parser.add_argument("query", nargs="+", help="Your natural language question")
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to retrieve (default: 4)")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY environment variable is not set.")

    if not os.path.isdir(CHROMA_DIR):
        raise SystemExit(f"ChromaDB not found at {CHROMA_DIR}. Run ingest.py first.")

    question = " ".join(args.query)
    print(f"\nQuestion: {question}\n")

    result = query(question, k=args.k)

    print(f"Answer:\n{result['answer']}\n")
    print(f"Sources:\n{format_sources(result['source_documents'])}")


if __name__ == "__main__":
    main()
